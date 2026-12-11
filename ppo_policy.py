"""Player-visible features, legal action masks, and the PPO actor-critic."""
from dataclasses import dataclass, field
from functools import lru_cache

import torch
from torch import nn
from torch.distributions import Categorical

from board import CENTERS, EDGES, POINTS, TOUCHES
from ppo_beliefs import BELIEF_DETAIL_SIZE, BELIEF_STATE_SIZE, opponent_affordability, robber_details
from ppo_graph import BOARD_SECTIONS, TILE_CHANNELS, GraphEncoder, action_nodes, port_features
from ppo_opening import OPENING_DETAIL_SIZE, opening_details
from ppo_road import ROAD_DETAIL_SIZE, ROAD_STATE_SIZE, RoadFeatures
from ppo_trade import TRADE_DETAIL_SIZE, TRADE_STATE_SIZE, TradeFeatures
from resource_tracker import ResourceTracker, discard_choices
from simulator import Action, SEATS, ZERO, bundle

PHASES = ("setup_settlement", "setup_road", "roll", "main", "discard", "robber", "free_road")
CARDS = ("knight", "roads", "plenty", "monopoly", "point")
KINDS = (
    "roll", "end", "settlement", "road", "city", "buy", "knight", "roads", "plenty",
    "monopoly", "robber", "bank", "offer", "counter", "accept", "reject", "confirm",
    "cancel", "discard", "skip",
)
KIND_INDEX = {kind: i for i, kind in enumerate(KINDS)}
RESOURCES = range(len(ZERO))
SINGLE = tuple(bundle([r]) for r in RESOURCES)
CERTAIN = torch.ones(1)
STATE_PREFIX_SIZE = len(PHASES) + 2
GLOBAL_STATE_SIZE = STATE_PREFIX_SIZE + len(SEATS)*11 + 2*len(CARDS) + 5 + 18
STATE_SIZE = GLOBAL_STATE_SIZE + sum(BOARD_SECTIONS[:3]) + 9*8
DETAIL_SIZE = 3 + 4 + 2*len(ZERO) + 1
WIDTH = 96


@lru_cache(maxsize=64)
def one_hot(value, size):
    return tuple(float(index == value) for index in range(size))


def relative(seat, origin):
    return None if seat is None else (seat - origin) % len(SEATS)


@lru_cache(maxsize=128)
def terrain_features(board):
    tiles, ports = [], []
    for resource, number in zip(board.resources, board.numbers):
        tiles.extend(one_hot(5 if resource is None else resource, 6))
        tiles.extend((number/12, pips(number)/5, 0.0))
    for a, b, kind in board.ports:
        ports.extend((a/len(POINTS), b/len(POINTS)))
        ports.extend(one_hot(5 if kind is None else kind, 6))
    return tuple(tiles), tuple(ports)


@lru_cache(maxsize=512)
def ownership_features(buildings, roads, seat):
    features = []
    for building in buildings:
        owner, level = building if building else (None, 0)
        features.extend(one_hot(relative(owner, seat), 4))
        features.append(level/2)
    for owner in roads:
        features.extend(one_hot(relative(owner, seat), 4))
    return tuple(features)


def state_features(view, tracker, trade=None, road=None, *, belief_features=False, graph=False):
    state = [float(view.phase == phase) for phase in PHASES]
    state.extend((min(view.turn, 400)/400, view.development_remaining/25))
    tiles, ports = terrain_features(view.board)
    state.extend(tiles)
    state[STATE_PREFIX_SIZE + (view.robber + 1)*TILE_CHANNELS - 1] = 1.0
    state.extend(ownership_features(view.buildings, view.roads, view.seat))
    state.extend(port_features(view.board) if graph else ports)
    for offset in SEATS:
        seat = (view.seat+offset) % len(SEATS)
        state.extend((view.scores[seat]/10, view.hand_sizes[seat]/30,
                      view.development_sizes[seat]/10, view.knights_played[seat]/14,
                      float(view.road_award == seat), float(view.army_award == seat)))
        state.extend(n/19 for n in tracker.expected_counts(seat))
    for card in CARDS:
        held = [turn for kind, turn in view.development if kind == card]
        state.extend((len(held)/14, sum(turn < view.turn for turn in held)/14))
    state.extend(n/19 for n in view.bank)
    offer = view.offer
    if offer:
        state.extend(one_hot(relative(offer.maker, view.seat), 4))
        state.extend(one_hot(relative(offer.target, view.seat), 4))
        state.extend(n/19 for n in (*offer.give, *offer.take))
    else:
        state.extend([0.0]*18)
    if trade is not None:
        state.extend(trade.summary)
    if road is not None:
        state.extend(road.summary)
    if belief_features:
        state.extend(opponent_affordability(view, tracker))
    return torch.tensor(state, dtype=torch.float32)


def pips(number):
    return 6 - abs(7-number) if number else 0


def location_features(view, vertices):
    x = sum(POINTS[v][0] for v in vertices)/len(vertices)
    y = sum(POINTS[v][1] for v in vertices)/len(vertices)
    adjacent = {tile for v in vertices for tile in TOUCHES[v]}
    production = sum(pips(view.board.numbers[tile]) for tile in adjacent)
    return x/6, y/9, production/30


def detail_features(view, action, afford):
    kind, args = action.kind, action.args
    location = (0, 0, 0)
    give = take = ZERO
    target = None
    probability = 0
    if kind in ("settlement", "city"):
        location = location_features(view, (args[0],))
    elif kind == "road":
        location = location_features(view, EDGES[args[0]])
    elif kind == "robber":
        tile, target = args
        x, y = CENTERS[tile]
        location = (x/6, y/9, pips(view.board.numbers[tile])/5)
    elif kind in ("offer", "counter"):
        target, give, take = args
        probability = afford[target][take.index(1)]
    elif kind == "bank":
        give, take = (SINGLE[resource] for resource in args)
    elif kind == "monopoly":
        take = SINGLE[args[0]]
    elif kind == "plenty":
        take = args
    elif kind == "discard":
        give = args
    return (*location, *one_hot(relative(target, view.seat), 4),
            *(n/4 for n in (*give, *take)), probability)


def candidates(view, last_offer, last_counter):
    """Expand simulator actions into valid detail choices from the acting seat's view."""
    for action in view.actions:
        kind = action.kind
        if kind in ("offer", "counter"):
            if view.turn == (last_offer if kind == "offer" else last_counter):
                continue
            opponents = (view.offer.maker,) if kind == "counter" else SEATS
            for rival in opponents:
                if rival == view.seat or not view.hand_sizes[rival]:
                    continue
                for outgoing in RESOURCES:
                    if view.hand[outgoing]:
                        for incoming in RESOURCES:
                            if outgoing != incoming:
                                yield Action(kind, (rival, SINGLE[outgoing], SINGLE[incoming]))
        elif kind == "discard":
            yield from (Action("discard", cards)
                        for cards in discard_choices(view.hand, sum(view.hand)//2))
        else:
            yield action


@dataclass
class Decision:
    state: torch.Tensor
    mask: torch.Tensor
    kind: int
    details: torch.Tensor
    choice: int
    node_indices: torch.Tensor | None = field(default=None, kw_only=True)


@dataclass
class Sample(Decision):
    log_prob: float
    value: float


class ActorCritic(nn.Module):
    def __init__(self, *, trade_features=False, road_features=False, opening_features=False,
                 belief_features=False, graph=False):
        super().__init__()
        self.trade_features = trade_features
        self.road_features = road_features
        self.opening_features = opening_features
        self.belief_features = belief_features
        self.graph = graph
        extra_state = (TRADE_STATE_SIZE*trade_features + ROAD_STATE_SIZE*road_features
                       + BELIEF_STATE_SIZE*belief_features)
        detail_size = (DETAIL_SIZE + TRADE_DETAIL_SIZE*trade_features
                       + ROAD_DETAIL_SIZE*road_features + OPENING_DETAIL_SIZE*opening_features
                       + BELIEF_DETAIL_SIZE*belief_features)
        if graph:
            self.encoder = GraphEncoder(STATE_PREFIX_SIZE, GLOBAL_STATE_SIZE + extra_state, WIDTH)
        else:
            self.encoder = nn.Sequential(nn.Linear(STATE_SIZE + extra_state, WIDTH), nn.Tanh(),
                                         nn.Linear(WIDTH, WIDTH), nn.Tanh())
        self.types = nn.Linear(WIDTH, len(KINDS))
        self.value = nn.Linear(WIDTH, 1)
        self.kind_embedding = nn.Embedding(len(KINDS), WIDTH)
        self.detail = nn.Linear(detail_size, WIDTH)
        self.detail_score = nn.Linear(WIDTH, 1)

    def encode(self, state):
        encoded = self.encoder(state)
        return encoded if self.graph else (encoded, None)

    def type_distribution(self, embedding, mask):
        return Categorical(logits=self.types(embedding).masked_fill(~mask, -torch.inf),
                           validate_args=self.training)

    def score_details(self, context, details):
        return self.detail_score(torch.tanh(context + self.detail(details))).squeeze(-1)

    def detail_distribution(self, embedding, kind, details, mask=None, *, nodes=None, node_indices=None):
        context = (embedding + self.kind_embedding(kind)).unsqueeze(-2)
        if nodes is not None:
            indices = node_indices.unsqueeze(-1).expand(*node_indices.shape, nodes.shape[-1])
            context = context + nodes.gather(-2, indices)
        logits = self.score_details(context, details)
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
        return Categorical(logits=logits, validate_args=self.training)


def action_groups(view, last_offer, last_counter):
    groups = {}
    for action in candidates(view, last_offer, last_counter):
        groups.setdefault(KIND_INDEX[action.kind], []).append(action)
    mask = torch.tensor([index in groups for index in range(len(KINDS))])
    return groups, mask


def action_details(view, options, tracker, trade=None, road=None, *, opening_features=False,
                   belief_features=False):
    afford = {}
    if options[0].kind in ("offer", "counter"):
        for target in {action.args[0] for action in options}:
            probabilities = tracker.hand_probabilities(target)
            afford[target] = [sum(p for h, p in probabilities.items() if h[r])
                              for r in RESOURCES]
    rows = [detail_features(view, action, afford) for action in options]
    if trade is not None:
        zeros = (0.0,)*TRADE_DETAIL_SIZE
        rows = [(*row, *trade.details.get(action, zeros)) for row, action in zip(rows, options)]
    if road is not None:
        zeros = (0.0,)*ROAD_DETAIL_SIZE
        rows = [(*row, *road.details.get(action, zeros)) for row, action in zip(rows, options)]
    if opening_features:
        rows = [(*row, *opening) for row, opening in zip(rows, opening_details(view, options))]
    if belief_features:
        rows = [(*row, *belief) for row, belief in zip(rows, robber_details(view, options, tracker))]
    return torch.tensor(rows)


@dataclass
class PolicyInput:
    groups: dict
    mask: torch.Tensor
    state: torch.Tensor
    trade: TradeFeatures | None
    road: RoadFeatures | None


class PpoBot:
    def __init__(self, model, seed, seat, *, record=False):
        self.model = model
        self.tracker = ResourceTracker(seat)
        self.rng = torch.Generator().manual_seed(seed)
        self.last_offer = self.last_counter = -1
        self.samples = [] if record else None

    def observe(self, view):
        self.tracker.update(view)

    def prepare(self, view):
        groups, mask = action_groups(view, self.last_offer, self.last_counter)
        if self.samples is None and not self.model.training and len(groups) == 1:
            forced = next(iter(groups.values()))
            if len(forced) == 1:
                # Preserve both sampling draws so later choices replay from the same seed.
                torch.multinomial(mask.float(), 1, generator=self.rng)
                torch.multinomial(CERTAIN, 1, generator=self.rng)
                return forced[0]
        trade = TradeFeatures(view, self.tracker, groups) if self.model.trade_features else None
        road = RoadFeatures(view, groups) if self.model.road_features else None
        state = state_features(view, self.tracker, trade, road,
                               belief_features=self.model.belief_features, graph=self.model.graph)
        return PolicyInput(groups, mask, state, trade, road)

    def detail_inputs(self, view, prepared, kind):
        options = prepared.groups[kind]
        details = action_details(view, options, self.tracker, prepared.trade, prepared.road,
                                 opening_features=self.model.opening_features,
                                 belief_features=self.model.belief_features)
        return options, details

    def remember(self, action, turn):
        if action.kind == "offer":
            self.last_offer = turn
        elif action.kind == "counter":
            self.last_counter = turn

    def finish_choice(self, view, action, *, prepared=None, embedding=None, nodes=None):
        self.remember(action, view.turn)
        return action

    @torch.no_grad()
    def choose(self, view):
        prepared = self.prepare(view)
        if isinstance(prepared, Action):
            return prepared
        embedding, nodes = self.model.encode(prepared.state)
        kinds = self.model.type_distribution(embedding, prepared.mask)
        kind = torch.multinomial(kinds.probs, 1, generator=self.rng).squeeze(0)
        options, details = self.detail_inputs(view, prepared, kind.item())
        node_indices = action_nodes(options) if nodes is not None else None
        choices = self.model.detail_distribution(embedding, kind, details,
                                                 nodes=nodes, node_indices=node_indices)
        choice = torch.multinomial(choices.probs, 1, generator=self.rng).squeeze(0)
        action = self.finish_choice(view, options[choice.item()], prepared=prepared,
                                    embedding=embedding, nodes=nodes)
        if self.samples is not None:
            self.samples.append(Sample(
                prepared.state, prepared.mask, kind.item(), details, choice.item(),
                (kinds.log_prob(kind) + choices.log_prob(choice)).item(),
                self.model.value(embedding).item(), node_indices=node_indices))
        return action
