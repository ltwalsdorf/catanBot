"""Compare legal main-turn actions using production, race, and rollout features."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain

import torch
from torch import nn

from board import INCIDENT, TOUCHES, road_expansion_sites, settlement_site_open
from ppo_graph import action_nodes
from ppo_policy import KIND_INDEX, KINDS, PpoBot, one_hot, pips
from ppo_road import projected_length, road_lengths
from ppo_trade import KINDS_WITH_EXCHANGES, exchange_terms
from resource_tracker import change
from simulator import Action, COSTS, DECK, SEATS, ZERO, Game, available_road_sites, bank_rate
from weighted_bot import PLANNING_WEIGHTS, settlement_value

GOALS = ("city", "settlement", "army", "road", "flexible")
GOAL_INDEX = {goal: i for i, goal in enumerate(GOALS)}
BUILD_GOALS = {"city": "city", "settlement": "settlement", "buy": "army", "knight": "army"}
OUTCOMES = ("win", "scoring_build", "longest_road", "largest_army")


@lru_cache(maxsize=8192)
def production(board, buildings, robber):
    """Expected resources per dice roll, by player and resource."""
    totals = [[0.0]*len(ZERO) for _ in SEATS]
    for vertex, building in enumerate(buildings):
        if building is None:
            continue
        seat, level = building
        for tile in TOUCHES[vertex]:
            resource = board.resources[tile]
            if tile != robber and resource is not None:
                totals[seat][resource] += level*pips(board.numbers[tile])/36
    return tuple(tuple(row) for row in totals)


@lru_cache(maxsize=8192)
def road_access(buildings, roads):
    return tuple(frozenset(available_road_sites(buildings, roads, seat)) for seat in SEATS)


def award_gap(counts, seat, holder, minimum):
    if holder == seat:
        return 0
    rival = max(counts[other] for other in SEATS if other != seat)
    return max(0, max(minimum, rival + 1) - counts[seat])


def forecast(cost, hand, output):
    """A rough acquisition time in rounds, capped for resources with no production."""
    return min(12.0, max(max(0, need-held)/max(0.08, 4*rate)
                         for need, held, rate in zip(cost, hand, output)))


class StrategyContext:
    def __init__(self, view, tracker):
        self.view = view
        self.tracker = tracker
        self.seat = view.seat
        self.output = production(view.board, view.buildings, view.robber)
        self.full_output = production(view.board, view.buildings, None)
        self.lengths = road_lengths(view.buildings, view.roads)
        self.access = road_access(view.buildings, view.roads)
        self.open_sites = tuple(v for v in range(len(view.buildings)) if settlement_site_open(view.buildings, v))
        self.settle_now = tuple(sum(any(view.roads[e] == seat for e in INCIDENT[v]) for v in self.open_sites)
                                for seat in SEATS)
        self.held_knights = sum(card == "knight" for card, _ in view.development)
        self.playable_knights = sum(card == "knight" and turn < view.turn for card, turn in view.development)
        hidden = view.development_remaining + sum(view.development_sizes[s] for s in SEATS if s != self.seat)
        unseen = DECK.count("knight") - sum(view.knights_played) - self.held_knights
        self.knight_chance = max(0, unseen)/hidden if hidden else 0
        self.army_gap = award_gap(view.knights_played, self.seat, view.army_award, 3)
        self.road_gap = award_gap(self.lengths, self.seat, view.road_award, 5)
        self.costs = self.goal_costs()
        self.before = self.goal_times(view.hand)

    def goal_costs(self):
        view, seat = self.view, self.seat
        needs_settlement = view.buildings.count((seat, 1)) < 5
        distance = 0 if self.settle_now[seat] else min(
            (steps + 1 for edge in self.access[seat]
             for _, steps in road_expansion_sites(view.buildings, view.roads, seat, edge)), default=None)
        settlement = (tuple(a + distance*b for a, b in zip(COSTS["settlement"], COSTS["road"]))
                      if needs_settlement and distance is not None else None)
        can_city = (seat, 1) in view.buildings and view.buildings.count((seat, 2)) < 4
        needed = max(0, self.army_gap - self.held_knights)
        buys = min(4, max(1, round(needed/max(0.15, self.knight_chance))))
        army = tuple(n*buys for n in COSTS["buy"]) if view.development_remaining and self.knight_chance > 0 else None
        if needed == 0 and self.held_knights and self.army_gap > 0:
            army = ZERO
        roads = min(3, max(1, self.road_gap))
        road = tuple(n*roads for n in COSTS["road"]) if self.access[seat] else None
        return COSTS["city"] if can_city else None, settlement, army, road

    def goal_times(self, hand):
        return tuple(forecast(cost, hand, self.output[self.seat]) if cost is not None else 12.0
                     for cost in self.costs)

    def state_features(self):
        view = self.view
        values = [self.knight_chance, self.held_knights/5, self.playable_knights/5,
                  *(time/12 for time in self.before)]
        for offset in SEATS:
            seat = (view.seat + offset) % len(SEATS)
            hand = view.hand if seat == view.seat else self.tracker.expected_counts(seat)
            values.extend((*self.output[seat], *self.full_output[seat], *(n/12 for n in hand),
                           *(2/bank_rate(view.board.ports, view.buildings, seat, r) for r in range(len(ZERO))),
                           self.lengths[seat]/15, (15 - view.roads.count(seat))/15,
                           len(self.access[seat])/15, self.settle_now[seat]/10,
                           award_gap(self.lengths, seat, view.road_award, 5)/15,
                           view.knights_played[seat]/8, view.development_sizes[seat]/8,
                           award_gap(view.knights_played, seat, view.army_award, 3)/8,
                           view.development_sizes[seat]*self.knight_chance/8, view.scores[seat]/10))
        return values

    def road_features(self, action):
        view, seat = self.view, self.seat
        edge, = action.args
        length = projected_length(view.buildings, view.roads, seat, edge)
        lengths = list(self.lengths)
        lengths[seat] = length
        claims = Game.award(lengths, 5, view.road_award) == seat and view.road_award != seat
        sites = road_expansion_sites(view.buildings, view.roads, seat, edge)
        reach = max((1/(1+distance) for _, distance in sites), default=0)
        rivals = sum(edge in self.access[s] for s in SEATS if s != seat)
        return ((length - self.lengths[seat])/8, float(claims), reach, rivals/3)

    def trade_features(self, action):
        view = self.view
        rival, give, take = exchange_terms(view, action)
        after = change(view.hand, give, take)
        if action.kind in ("offer", "counter"):
            chance = self.tracker.afford_probability(rival, take)
        else:
            chance = 1.0
        gains = tuple(before - time for before, time in zip(self.before, self.goal_times(after)))
        return after, gains, chance, (view.scores[rival]/10 if rival is not None else 0)

    def goal_for(self, action):
        if action.kind in BUILD_GOALS:
            return BUILD_GOALS[action.kind]
        if action.kind == "road":
            gain, claims, reach, _ = self.road_features(action)
            nearby = self.road_gap <= 2 and self.view.scores[self.seat] >= 6
            return "road" if claims or (gain > 0 and nearby) or reach == 0 else "settlement"
        if action.kind in KINDS_WITH_EXCHANGES:
            _, gains, _, _ = self.trade_features(action)
            best = max(range(len(gains)), key=gains.__getitem__)
            return GOALS[best] if gains[best] > 0 else "flexible"
        return "flexible"

    def wins_now(self, action):
        score = self.view.scores[self.seat]
        if action.kind in ("city", "settlement"):
            return score >= 9
        if action.kind == "road":
            return score >= 8 and bool(self.road_features(action)[1])
        return action.kind == "knight" and score >= 8 and self.army_gap == 1

    def action_features(self, action):
        view = self.view
        road = self.road_features(action) if action.kind == "road" else (0.0,)*4
        hand = view.hand
        chance = rival_score = 0.0
        if action.kind in KINDS_WITH_EXCHANGES:
            hand, _, chance, rival_score = self.trade_features(action)
        elif action.kind in COSTS:
            hand = change(hand, COSTS[action.kind])
        build_output = [0.0]*len(ZERO)
        if action.kind in ("city", "settlement"):
            for tile in TOUCHES[action.args[0]]:
                resource = view.board.resources[tile]
                if resource is not None and tile != view.robber:
                    build_output[resource] += pips(view.board.numbers[tile])/36
        after = self.goal_times(hand)
        return (*road, chance, rival_score, *build_output, *(n/12 for n in hand),
                *(time/12 for time in after), *((before-time)/12 for before, time in zip(self.before, after)))


@dataclass(frozen=True)
class Plan:
    action: Action
    goal: str
    wins_now: bool


def plan_candidates(bot, view, prepared, embedding, nodes, original, *, limit=6):
    """Nominate across build and trade types before comparing their win probabilities."""
    context = StrategyContext(view, bot.tracker)
    state = torch.tensor(context.state_features())
    type_probs = bot.model.type_distribution(embedding, prepared.mask).logits
    priors, detail_rows, locations = {}, {}, {}
    grouped = {}
    for kind, options in prepared.groups.items():
        _, details = bot.detail_inputs(view, prepared, kind)
        indices = action_nodes(options)
        distribution = bot.model.detail_distribution(embedding, torch.tensor(kind), details,
                                                     nodes=nodes, node_indices=indices)
        type_probability = float(type_probs[kind])
        for action, detail, index, probability in zip(options, details, indices, distribution.logits.tolist()):
            priors[action] = min(0.0, max(-20.0, type_probability + probability))
            detail_rows[action] = detail
            locations[action] = nodes[index]
        grouped[KINDS[kind]] = sorted(options, key=priors.__getitem__, reverse=True)

    def best(kinds):
        return max((grouped[kind][0] for kind in kinds if kind in grouped), key=priors.__getitem__, default=None)

    exchanges = [action for kind in KINDS_WITH_EXCHANGES for action in grouped.get(kind, ())]

    def trade_rank(action):
        _, gains, chance, threat = context.trade_features(action)
        return max(gains)*chance - 0.12*threat + 0.05*priors[action]

    exchanges.sort(key=trade_rank, reverse=True)
    direct = [best(kinds) for kinds in (("city", "settlement"), ("buy", "knight"), ("road",))]
    winning = next((action for action in priors if context.wins_now(action)), None)
    nominees = [original, winning, best(("end", "reject", "cancel")), *direct, next(iter(exchanges), None)]
    nominees.extend(best((kind,)) for kind in ("city", "settlement", "buy", "knight", "accept", "confirm"))
    roads = grouped.get("road", ())
    if roads:
        nominees.append(max(roads, key=lambda action: context.road_features(action)[:2]))
        nominees.append(max(roads, key=lambda action: context.road_features(action)[2:]))
    nominees.extend(exchanges)
    nominees.extend(sorted(priors, key=priors.__getitem__, reverse=True))
    actions = list(dict.fromkeys(action for action in nominees if action is not None))[:limit]
    plans = [Plan(action, context.goal_for(action), context.wins_now(action)) for action in actions]
    rows = []
    for plan in plans:
        action = plan.action
        extra = (*one_hot(KIND_INDEX[action.kind], len(KINDS)),
                 *one_hot(GOAL_INDEX[plan.goal], len(GOALS)), priors[action]/10,
                 *context.action_features(action))
        rows.append(torch.cat((embedding, locations[action], state, detail_rows[action], torch.tensor(extra))))
    return plans, torch.stack(rows)


class ActionReranker(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.inputs = inputs
        self.network = nn.Sequential(nn.Linear(inputs, 48), nn.SiLU(), nn.Linear(48, len(OUTCOMES)))
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))

    def forward(self, rows):
        return self.network(((rows - self.mean)/self.scale).clamp(-5, 5))


class StrategicBot(PpoBot):
    def finish_choice(self, view, action, *, prepared=None, embedding=None, nodes=None):
        reranker = getattr(self.model, "action_reranker", None)
        if reranker is not None and view.phase == "main" and prepared is not None:
            plans, rows = plan_candidates(self, view, prepared, embedding, nodes, action)
            winner = next((plan.action for plan in plans if plan.wins_now), None)
            action = winner if winner is not None else plans[reranker(rows)[:, 0].argmax().item()].action
        return super().finish_choice(view, action)


class PlanFollower(PpoBot):
    """Follow a nominated goal briefly in simulated continuations."""
    goal = "flexible"
    plan_until = -1

    def finish_choice(self, view, action, *, prepared=None, embedding=None, nodes=None):
        if (view.phase == "main" and view.offer is None and prepared is not None
                and self.goal != "flexible" and view.turn < self.plan_until):
            context = StrategyContext(view, self.tracker)
            action = self.follow_plan(view, action, prepared, context)
        return super().finish_choice(view, action)

    def follow_plan(self, view, original, prepared, context):
        def options(kind):
            return prepared.groups.get(KIND_INDEX[kind], ())

        if view.scores[view.seat] >= 8:
            winner = next((action for action in chain.from_iterable(prepared.groups.values())
                           if context.wins_now(action)), None)
            if winner is not None:
                return winner

        goal = self.goal
        goal_index = GOAL_INDEX[goal]
        if context.costs[goal_index] is None:
            return original
        if context.before[goal_index] > 2 and original.kind in ("settlement", "city"):
            return original
        if goal == "army":
            preferred = options("knight") or options("buy")
        else:
            preferred = options(goal)
        if preferred and goal != "road":
            if original in preferred:
                return original
            if goal == "army":
                return preferred[0]
            return max(preferred, key=lambda action: settlement_value(view, action.args[0], PLANNING_WEIGHTS))
        if goal in ("road", "settlement") and options("road"):
            index = 0 if goal == "road" else 2
            road = max(options("road"), key=lambda action: context.road_features(action)[index])
            if context.road_features(road)[index] > 0:
                return road

        def gain(action):
            _, gains, chance, threat = context.trade_features(action)
            return gains[goal_index]*chance - 0.12*threat

        trade = max(chain(options("offer"), options("bank")), key=gain, default=None)
        if trade is not None and gain(trade) > 0.15:
            return trade
        if context.before[goal_index] <= 2 and original.kind in COSTS:
            return options("end")[0]
        return original
