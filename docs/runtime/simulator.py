"""Deterministic rules engine. Agents receive only Observation objects."""
from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from random import Random

from board import Board, EDGES, INCIDENT, NEIGHBORS, TILES, TOUCHES, POINTS

SEATS = range(4)
ZERO = (0,)*5
COSTS = {"road": (1, 1, 0, 0, 0), "settlement": (1, 1, 1, 1, 0),
         "city": (0, 0, 0, 2, 3), "buy": (0, 0, 1, 1, 1)}
DECK = ("knight",)*14 + ("roads", "plenty", "monopoly")*2 + ("point",)*5
SETUP = (0, 1, 2, 3, 3, 2, 1, 0)


def covers(hand, cost):
    return all(a >= b for a, b in zip(hand, cost))


def bundle(indices):
    return tuple(indices.count(r) for r in range(5))


def bank_rate(ports, buildings, seat, resource):
    return min([4] + [2 if kind == resource else 3 for a, b, kind in ports
                      if kind in (None, resource) and any(
                          buildings[v] and buildings[v][0] == seat for v in (a, b))])


def longest_road(buildings, roads, seat):
    def walk(vertex, used):
        if used and buildings[vertex] and buildings[vertex][0] != seat:
            return 0
        return max((1 + walk(next(v for v in EDGES[e] if v != vertex), used | {e})
                    for e in INCIDENT[vertex] if roads[e] == seat and e not in used),
                   default=0)
    starts = {v for e, owner in enumerate(roads) if owner == seat for v in EDGES[e]}
    return max((walk(v, set()) for v in starts), default=0)


def available_road_sites(buildings, roads, seat):
    """Board-legal road placements, before checking the player's resources."""
    if roads.count(seat) == 15:
        return []
    return [edge for edge, ends in enumerate(EDGES) if roads[edge] is None
            and any((buildings[v] and buildings[v][0] == seat)
                    or (buildings[v] is None and any(roads[i] == seat for i in INCIDENT[v])) for v in ends)]


@dataclass(frozen=True)
class Action:
    kind: str
    args: tuple = ()


@dataclass(frozen=True)
class Offer:
    maker: int
    target: int
    give: tuple
    take: tuple


@dataclass(frozen=True)
class Event:
    kind: str
    data: tuple
    viewers: tuple | None = None


@dataclass
class Player:
    cards: list = field(default_factory=lambda: list(ZERO))
    development: list = field(default_factory=list)
    knights: int = 0


@dataclass(frozen=True)
class Observation:
    seat: int
    turn: int
    phase: str
    board: Board
    robber: int
    buildings: tuple
    roads: tuple
    hand: tuple
    hand_sizes: tuple
    development: tuple
    development_sizes: tuple
    scores: tuple
    bank: tuple
    offer: Offer | None
    actions: tuple
    events: tuple
    knights_played: tuple = (0,)*len(SEATS)
    road_award: int | None = None
    army_award: int | None = None
    development_remaining: int = len(DECK)


@dataclass(frozen=True)
class ResourceObservation:
    seat: int
    hand: tuple
    hand_sizes: tuple
    bank: tuple
    events: tuple


class Game:
    def __init__(self, seed=0, *, board=None, dice=(), deck=None, balanced=False,
                 public_discards=True):
        self.rng = Random(seed)
        self.board = board or Board.generate(self.rng)
        self.bank = [19]*5
        self.deck = list(DECK if deck is None else reversed(deck))
        if deck is None:
            self.rng.shuffle(self.deck)
        self.players = [Player() for _ in SEATS]
        self.buildings = [None]*len(POINTS)
        self.roads = [None]*len(EDGES)
        self.events = []
        self.robber = self.board.resources.index(None)
        self.dice = iter(dice)
        self.balanced = balanced
        self.dice_deck = []
        self.previous_roll = None
        self.public_discards = public_discards
        self.turn = 0
        self.active = 0
        self.setup = 0
        self.anchor = None
        self.phase = "setup_settlement"
        self.resume_phase = None
        self.discards = []
        self.free_roads = 0
        self.played = False
        self.road_award = self.army_award = self.winner = None
        self.offer = None
        self.accepted = False
        self.responses = []

    @property
    def actor(self):
        if self.discards:
            return self.discards[0]
        if self.offer and not self.accepted:
            return self.offer.target
        return self.active

    def emit(self, kind, *data, viewers=None):
        self.events.append(Event(kind, data, viewers))

    def view(self, offset=0, *, seat=None):
        seat = self.actor if seat is None else seat
        player = self.players[seat]
        return Observation(seat, self.turn, self.phase, self.board, self.robber,
                           tuple(self.buildings), tuple(self.roads), tuple(player.cards),
                           tuple(sum(p.cards) for p in self.players), tuple(player.development),
                           tuple(len(p.development) for p in self.players),
                           tuple(self.score(p, p == seat or p == self.winner) for p in SEATS), tuple(self.bank),
                           self.offer, tuple(self.legal_actions()) if seat == self.actor else (),
                           tuple(e for e in self.events[offset:] if e.viewers is None
                                 or seat in e.viewers),
                           tuple(p.knights for p in self.players), self.road_award,
                           self.army_award, len(self.deck))

    def resource_views(self, offset, seats):
        """Share the public resource snapshot across tracker-only observers."""
        sizes = tuple(sum(p.cards) for p in self.players)
        bank = tuple(self.bank)
        events = self.events[offset:]
        for seat in seats:
            visible = tuple(e for e in events if e.viewers is None or seat in e.viewers)
            yield ResourceObservation(seat, tuple(self.players[seat].cards), sizes, bank, visible)

    def score(self, seat, private=False):
        return (sum(b[1] for b in self.buildings if b and b[0] == seat)
                + 2*(self.road_award == seat) + 2*(self.army_award == seat)
                + (sum(card == "point" for card, _ in self.players[seat].development)
                   if private else 0))

    def site_open(self, vertex):
        return self.buildings[vertex] is None and all(
            self.buildings[n] is None for n in NEIGHBORS[vertex])

    def road_sites(self, seat):
        return available_road_sites(self.buildings, self.roads, seat)

    def rate(self, seat, resource):
        return bank_rate(self.board.ports, self.buildings, seat, resource)

    def legal_actions(self):
        seat = self.actor
        hand = self.players[seat].cards
        phase = self.phase
        if self.winner is not None:
            return []
        if phase == "setup_settlement":
            return [Action("settlement", (v,)) for v in range(len(POINTS)) if self.site_open(v)]
        if phase == "setup_road":
            return [Action("road", (e,)) for e in INCIDENT[self.anchor] if self.roads[e] is None]
        if phase == "discard":
            return [Action("discard")]
        if phase == "robber":
            actions = []
            for tile, corners in enumerate(TILES):
                if tile != self.robber:
                    victims = sorted({self.buildings[v][0] for v in corners
                                      if self.buildings[v] and self.buildings[v][0] != seat
                                      and sum(self.players[self.buildings[v][0]].cards)})
                    actions.extend(Action("robber", (tile, victim)) for victim in victims or [None])
            return actions
        if phase == "free_road":
            return [Action("road", (e,)) for e in self.road_sites(seat)] or [Action("skip")]
        if self.offer:
            if self.accepted:
                can_pay = covers(self.players[self.offer.maker].cards, self.offer.give) and covers(
                    self.players[self.offer.target].cards, self.offer.take)
                return [Action("cancel")] + ([Action("confirm")] if can_pay else [])
            actions = [Action("reject"), Action("counter")]
            if covers(hand, self.offer.take):
                actions.append(Action("accept"))
            return actions

        actions = [Action("roll" if phase == "roll" else "end")]
        if not self.played:
            for card in sorted({card for card, turn in self.players[seat].development
                                if turn < self.turn and card != "point"
                                and (phase != "roll" or card == "knight")}):
                if card == "monopoly":
                    actions.extend(Action(card, (r,)) for r in range(5))
                elif card == "plenty":
                    count = min(2, sum(self.bank))
                    actions.extend(Action(card, bundle(rs)) for rs in
                                   combinations_with_replacement(range(5), count)
                                   if count and covers(self.bank, bundle(rs)))
                elif card != "roads" or self.road_sites(seat):
                    actions.append(Action(card))
        if phase == "roll":
            return actions
        if covers(hand, COSTS["road"]):
            actions.extend(Action("road", (e,)) for e in self.road_sites(seat))
        if covers(hand, COSTS["settlement"]) and self.buildings.count((seat, 1)) < 5:
            actions.extend(Action("settlement", (v,)) for v in range(len(POINTS))
                           if self.site_open(v) and any(self.roads[e] == seat for e in INCIDENT[v]))
        if covers(hand, COSTS["city"]) and self.buildings.count((seat, 2)) < 4:
            actions.extend(Action("city", (v,)) for v, b in enumerate(self.buildings) if b == (seat, 1))
        if self.deck and covers(hand, COSTS["buy"]):
            actions.append(Action("buy"))
        for give, amount in enumerate(hand):
            rate = self.rate(seat, give)
            if amount >= rate:
                actions.extend(Action("bank", (give, take)) for take in range(5)
                               if take != give and self.bank[take])
        if sum(hand):
            actions.append(Action("offer"))
        return actions

    def validate(self, action):
        kind, args = action.kind, action.args
        if kind in ("offer", "counter", "discard"):
            if Action(kind) not in self.legal_actions():
                raise ValueError("Action unavailable")
            hand = self.players[self.actor].cards
            if kind == "discard":
                if not self.valid_bundle(args) or sum(args) != sum(hand)//2 or not covers(hand, args):
                    raise ValueError("Invalid discard")
                return
            if len(args) != 3:
                raise ValueError("Expected target, give and take")
            target, give, take = args
            allowed = (self.offer.maker,) if kind == "counter" else (*SEATS, None)
            if (target not in allowed or target == self.actor or not self.valid_bundle(give)
                    or not self.valid_bundle(take) or not sum(give) or not sum(take)
                    or any(a and b for a, b in zip(give, take)) or not covers(hand, give)):
                raise ValueError("Invalid trade offer")
        elif action not in self.legal_actions():
            raise ValueError(f"Illegal action: {action}")

    @staticmethod
    def valid_bundle(cards):
        return isinstance(cards, tuple) and len(cards) == 5 and all(
            type(n) is int and 0 <= n <= 19 for n in cards)

    def transfer(self, source, target, cards):
        src = self.bank if source is None else self.players[source].cards
        dst = self.bank if target is None else self.players[target].cards
        for r, count in enumerate(cards):
            src[r] -= count
            dst[r] += count

    def step(self, action):
        self.validate(action)
        kind, args = action.kind, action.args
        seat = self.actor
        if self.phase.startswith("setup"):
            self.place_initial(kind, args[0])
        elif kind == "roll":
            self.roll()
        elif kind == "end":
            self.active = (seat+1) % 4
            self.turn += 1
            self.phase = "roll"
            self.played = False
            self.emit("turn", self.active)
        elif kind == "discard":
            self.transfer(seat, None, args)
            self.emit("discard", seat, sum(args))
            self.emit("discard_cards", seat, args, viewers=None if self.public_discards else (seat,))
            self.discards.pop(0)
            if not self.discards:
                self.phase = "robber"
        elif kind == "robber":
            self.move_robber(*args)
        elif self.offer or kind == "offer":
            self.trade(kind, args, seat)
        elif kind in ("road", "settlement", "city", "buy"):
            self.build(kind, args, seat)
        elif kind == "bank":
            give, take = args
            paid, received = bundle([give]*self.rate(seat, give)), bundle([take])
            self.transfer(seat, None, paid)
            self.transfer(None, seat, received)
            self.emit("bank_trade", seat, paid, received)
        elif kind == "skip":
            self.phase = self.resume_phase
        else:
            self.play_card(kind, args, seat)
        if not self.phase.startswith("setup") and self.score(self.active, True) >= 10:
            self.winner = self.active
            self.phase = "finished"
            self.emit("win", self.winner, self.score(self.winner, True))

    def place_initial(self, kind, site):
        seat = self.active
        self.emit("build", seat, kind, site, ZERO)
        if kind == "settlement":
            self.buildings[site] = (seat, 1)
            self.anchor = site
            self.phase = "setup_road"
            if self.setup >= 4:
                cards = bundle([self.board.resources[t] for t in TOUCHES[site]
                                if self.board.resources[t] is not None])
                self.transfer(None, seat, cards)
                self.emit("gain", seat, cards)
        else:
            self.roads[site] = seat
            self.setup += 1
            self.phase = "setup_settlement" if self.setup < len(SETUP) else "roll"
            self.active = SETUP[self.setup] if self.setup < len(SETUP) else 0

    def roll(self):
        roll = next(self.dice, None)
        if roll is None:
            if self.balanced:
                if len(self.dice_deck) <= 12:
                    self.dice_deck = [a+b for a in range(1, 7) for b in range(1, 7)]
                weights = [0.7 if n == self.previous_roll else 1 for n in self.dice_deck]
                index = self.rng.choices(range(len(weights)), weights)[0]
                roll = self.dice_deck.pop(index)
            else:
                roll = self.rng.randint(1, 6) + self.rng.randint(1, 6)
        self.previous_roll = roll
        self.emit("roll", self.active, roll)
        self.phase = "main"
        if roll == 7:
            self.discards = [(self.active+i)%4 for i in SEATS
                             if sum(self.players[(self.active+i)%4].cards) > 7]
            self.resume_phase = "main"
            self.phase = "discard" if self.discards else "robber"
            return
        claims = [[0]*5 for _ in SEATS]
        for tile, number in enumerate(self.board.numbers):
            if number == roll and tile != self.robber:
                for vertex in TILES[tile]:
                    if building := self.buildings[vertex]:
                        seat, level = building
                        claims[seat][self.board.resources[tile]] += level
        for resource in range(5):
            owing = [claim[resource] for claim in claims if claim[resource]]
            if sum(owing) > self.bank[resource]:
                for claim in claims:
                    claim[resource] = min(claim[resource], self.bank[resource]) if len(owing) == 1 else 0
        for seat, claim in enumerate(claims):
            if any(claim):
                self.transfer(None, seat, claim)
                self.emit("gain", seat, tuple(claim))

    def move_robber(self, tile, victim):
        self.robber = tile
        self.emit("robber", self.active, tile)
        if victim is not None:
            resource = self.rng.choices(range(5), self.players[victim].cards)[0]
            self.transfer(victim, self.active, bundle([resource]))
            self.emit("steal", self.active, victim)
            self.emit("stolen_resource", self.active, victim, resource, viewers=(self.active, victim))
        self.phase = self.resume_phase

    def trade(self, kind, args, seat):
        if kind == "offer":
            target, give, take = args
            self.responses = ([p for p in SEATS if p != seat and p != target]
                              if target is None else [])
            target = self.responses.pop(0) if target is None else target
            self.offer = Offer(seat, target, give, take)
            self.emit("offer", self.offer)
        elif kind == "counter":
            self.offer = Offer(seat, args[0], args[1], args[2])
            self.responses = []
            self.emit("counter", self.offer)
        elif kind == "accept":
            self.accepted = True
            self.emit("accept", seat)
        elif kind == "reject" and self.responses:
            offer = self.offer
            self.emit("reject", seat)
            self.offer = Offer(offer.maker, self.responses.pop(0), offer.give, offer.take)
        else:
            offer = self.offer
            if kind == "confirm":
                self.transfer(offer.maker, offer.target, offer.give)
                self.transfer(offer.target, offer.maker, offer.take)
                self.emit("trade", offer)
            else:
                self.emit(kind, seat)
            self.offer = None
            self.responses = []
            self.accepted = False

    def build(self, kind, args, seat):
        free = self.phase == "free_road"
        cost = ZERO if free else COSTS[kind]
        self.transfer(seat, None, cost)
        if kind == "buy":
            card = self.deck.pop()
            self.players[seat].development.append((card, self.turn))
            self.emit("buy", seat, cost)
            self.emit("draw", seat, card, viewers=(seat,))
            return
        site = args[0]
        if kind == "road":
            self.roads[site] = seat
        else:
            self.buildings[site] = (seat, 1 if kind == "settlement" else 2)
        self.emit("build", seat, kind, site, cost)
        if kind != "city":
            self.road_award = self.award([self.longest_road(p) for p in SEATS], 5, self.road_award)
        if free:
            self.free_roads -= 1
            if not self.free_roads or not self.road_sites(seat):
                self.phase = self.resume_phase

    def play_card(self, kind, args, seat):
        player = self.players[seat]
        player.development.remove(next(card for card in player.development
                                       if card[0] == kind and card[1] < self.turn))
        self.played = True
        self.emit("development", seat, kind)
        if kind == "knight":
            player.knights += 1
            self.army_award = self.award([p.knights for p in self.players], 3, self.army_award)
            self.resume_phase, self.phase = self.phase, "robber"
        elif kind == "roads":
            self.resume_phase, self.phase = self.phase, "free_road"
            self.free_roads = 2
        elif kind == "plenty":
            self.transfer(None, seat, args)
            self.emit("gain", seat, args)
        elif kind == "monopoly":
            resource = args[0]
            self.emit("monopoly", seat, resource)
            for other in SEATS:
                if other != seat:
                    cards = bundle([resource]*self.players[other].cards[resource])
                    self.transfer(other, seat, cards)

    @staticmethod
    def award(values, minimum, holder):
        best = max(values)
        leaders = [p for p in SEATS if values[p] == best]
        if best < minimum:
            return None
        if holder in leaders:
            return holder
        return leaders[0] if len(leaders) == 1 else None

    def longest_road(self, seat):
        return longest_road(self.buildings, self.roads, seat)

    def check_invariants(self):
        for r, quantity in enumerate(self.bank):
            holdings = [p.cards[r] for p in self.players]
            if min(quantity, *holdings) < 0 or quantity + sum(holdings) != 19:
                raise AssertionError("Resource conservation failed")
        for seat in SEATS:
            if (self.roads.count(seat) > 15 or self.buildings.count((seat, 1)) > 5
                    or self.buildings.count((seat, 2)) > 4):
                raise AssertionError("Piece supply exceeded")
        if any(self.buildings[n] for v, b in enumerate(self.buildings) if b for n in NEIGHBORS[v]):
            raise AssertionError("Settlement distance violated")
