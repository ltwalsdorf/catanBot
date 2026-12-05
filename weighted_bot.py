"""Weighted Catan policy with optional opponent-hand estimates."""
from dataclasses import dataclass
from functools import lru_cache

from board import EDGES, INCIDENT, NEIGHBORS, TILES, TOUCHES
from resource_tracker import ResourceTracker, change
from run import Bot
from simulator import Action, COSTS, DECK, Game, SEATS, bank_rate, bundle, longest_road


@dataclass(frozen=True)
class Weights:
    production: float = 1
    diversity: float = 1
    expansion: float = 0.8
    development: float = 4
    trading: float = 1
    city_resources: float = 0
    city_focus: float = 0
    plan_builds: bool = False
    robber_hand: float = 0
    road_race: float = 0
    army_race: float = 0


TUNED_WEIGHTS = Weights(production=1.3, diversity=1.2, expansion=1.8, development=0.5, trading=3)


PLANNING_WEIGHTS = Weights(production=1.3, diversity=1.2, expansion=1,
                           development=0.5, trading=1, plan_builds=True)


def build_objectives(view):
    return position_build_objectives(view.buildings, view.roads, view.seat)


@lru_cache(maxsize=2048)
def position_build_objectives(buildings, roads, seat):
    settlement = any(buildings[v] is None and all(buildings[n] is None for n in NEIGHBORS[v])
                     and any(roads[e] == seat for e in INCIDENT[v])
                     for v in range(len(buildings)))
    options = {}
    if buildings.count((seat, 1)) < 5:
        options["settlement"] = 4.5 if settlement else 1.2
    if buildings.count((seat, 2)) < 4 and (seat, 1) in buildings:
        options["city"] = 5
    if roads.count(seat) < 15:
        options["road"] = 0.9
    options["buy"] = 1.4
    return tuple(options.items())


@lru_cache(maxsize=8192)
def build_deficit(hand, cost):
    return sum(max(0, n-h) for h, n in zip(hand, cost))


@lru_cache(maxsize=4096)
def hand_progress(hand, objectives):
    progress = max(value / (1 + build_deficit(hand, COSTS[kind]))**2
                   for kind, value in objectives)
    return progress + 0.12*sum(min(n, 3) for n in hand)


class WeightedBot(Bot):
    def __init__(self, seed, seat, weights=Weights(), *, use_tracker=True):
        super().__init__(seed)
        self.weights = weights
        self.tracker = ResourceTracker(seat) if use_tracker else None

    def observe(self, view):
        if self.tracker is not None:
            self.tracker.update(view)

    def site_value(self, view, site):
        tiles = [t for t in TOUCHES[site] if view.board.numbers[t]]
        production = sum(6 - abs(7 - view.board.numbers[t]) for t in tiles)
        city_production = sum(6 - abs(7 - view.board.numbers[t]) for t in tiles
                              if view.board.resources[t] in (3, 4))
        resources = {view.board.resources[t] for t in tiles}
        existing = {view.board.resources[t] for v, building in enumerate(view.buildings)
                    if building and building[0] == view.seat for t in TOUCHES[v]}
        return (self.weights.production*production/4
                + self.weights.diversity*len(resources - existing)
                + self.weights.city_resources*city_production/4)

    @staticmethod
    def open_site(view, vertex):
        return view.buildings[vertex] is None and all(
            view.buildings[n] is None for n in NEIGHBORS[vertex])

    def road_value(self, view, edge):
        if self.weights.plan_builds:
            return self.expansion_value(view, edge)
        best = 0
        for vertex in EDGES[edge]:
            if view.buildings[vertex] is not None:
                continue
            if self.open_site(view, vertex) and not any(
                    view.roads[e] == view.seat for e in INCIDENT[vertex]):
                best = max(best, self.site_value(view, vertex))
            for onward in INCIDENT[vertex]:
                if onward == edge or view.roads[onward] is not None:
                    continue
                destination = next(v for v in EDGES[onward] if v != vertex)
                if self.open_site(view, destination) and not any(
                        view.roads[e] == view.seat for e in INCIDENT[destination]):
                    best = max(best, self.site_value(view, destination)/2)
        return best

    def expansion_value(self, view, edge):
        """Score the best new settlement reachable after committing this road."""
        def connected(vertex):
            return any(view.roads[e] == view.seat for e in INCIDENT[vertex])

        ends = EDGES[edge]
        frontier = {v for v in ends if view.buildings[v] is None and not connected(v)}
        visited = set(ends)
        best = 0
        for additional in range(4):
            following = set()
            for vertex in frontier:
                if self.open_site(view, vertex):
                    best = max(best, self.site_value(view, vertex) / (1 + 1.5*additional))
                for onward in INCIDENT[vertex]:
                    if view.roads[onward] is not None:
                        continue
                    destination = next(v for v in EDGES[onward] if v != vertex)
                    if (destination not in visited and view.buildings[destination] is None
                            and not connected(destination)):
                        following.add(destination)
            visited.update(following)
            frontier = following
            if not frontier:
                break
        return best

    def build_progress(self, view, hand):
        return hand_progress(hand, build_objectives(view))

    def hand_value(self, hand):
        objectives = {"settlement": 3.5, "city": 4 + self.weights.city_focus,
                      "buy": self.weights.development/2}
        return max(value/(1 + sum(max(0, n-h) for h, n in zip(hand, COSTS[kind])))
                   for kind, value in objectives.items()) + 0.22*sum(min(n, 3) for n in hand)

    def exchange_value(self, view, rival, give, take):
        after = change(view.hand, give, take)
        if self.weights.plan_builds:
            gain = self.build_progress(view, after) - self.build_progress(view, view.hand)
        else:
            gain = self.hand_value(after) - self.hand_value(view.hand)
        threat = max(0, view.scores[rival] - 5) if rival is not None else 0
        return gain - threat*(0.12 + 0.08*sum(give))

    def offers(self, view):
        for outgoing, quantity in enumerate(view.hand):
            if quantity < 2:
                continue
            give = bundle([outgoing])
            for incoming, held in enumerate(view.hand):
                if incoming == outgoing or held > 1:
                    continue
                take = bundle([incoming])
                for rival in SEATS:
                    if rival == view.seat or not view.hand_sizes[rival]:
                        continue
                    gain = self.exchange_value(view, rival, give, take)
                    if gain <= 0:
                        continue
                    chance = self.tracker.afford_probability(rival, take) if self.tracker else 1
                    yield self.weights.trading * gain * chance - 0.04, Action(
                        "offer", (rival, give, take))

    def choose(self, view):
        if view.phase == "discard":
            return super().choose(view)
        if view.offer:
            offer = view.offer
            kinds = {action.kind for action in view.actions}
            if "cancel" in kinds:
                return Action("confirm" if "confirm" in kinds else "cancel")
            if "accept" not in kinds:
                return Action("reject")
            gain = self.exchange_value(view, offer.maker, offer.take, offer.give)
            return Action("accept" if gain > 0 else "reject")

        road_lengths = None
        if self.weights.road_race and any(a.kind == "road" for a in view.actions):
            road_lengths = tuple(longest_road(view.buildings, view.roads, seat) for seat in SEATS)
        candidates = [(self.score(view, action, road_lengths), action) for action in view.actions
                      if action.kind != "offer"]
        if Action("offer") in view.actions and self.last_offer != view.turn:
            candidates.extend(self.offers(view))
        _, chosen = max(candidates, key=lambda item: item[0] + self.rng.random()*0.001)
        if chosen.kind == "offer":
            self.last_offer = view.turn
        return chosen

    def steal_value(self, view, victim):
        """Expected build progress from a uniformly drawn card in the victim's hand."""
        current = self.build_progress(view, view.hand)
        gains = [self.build_progress(view, change(view.hand, take=bundle([resource]))) - current
                 for resource in range(len(view.hand))]
        counts = self.tracker.expected_counts(victim)
        return sum(n*gain for n, gain in zip(counts, gains)) / view.hand_sizes[victim]

    @staticmethod
    def award_progress(view, counts, next_count, threshold, holder):
        seat = view.seat
        if next_count <= counts[seat]:
            return 0
        updated = list(counts)
        updated[seat] = next_count
        if holder != seat and Game.award(updated, threshold, holder) == seat:
            return 100 if view.scores[seat] >= 8 else 5
        rival = max(counts[p] for p in SEATS if p != seat)
        if holder == seat:
            return 1 if counts[seat] - rival <= 1 else 0
        target = max(threshold, rival + 1)
        gap = target - next_count
        return {1: 2, 2: 0.75}.get(gap, 0)

    def road_race_bonus(self, view, edge, counts):
        roads = list(view.roads)
        roads[edge] = view.seat
        length = longest_road(view.buildings, roads, view.seat)
        return self.award_progress(view, counts, length, 5, view.road_award)

    def knight_purchase_bonus(self, view):
        held = sum(card == "knight" for card, _ in view.development)
        unaccounted = DECK.count("knight") - sum(view.knights_played) - held
        hidden = view.development_remaining + sum(view.development_sizes[p]
                                                for p in SEATS if p != view.seat)
        if unaccounted <= 0 or not hidden:
            return 0
        counts = list(view.knights_played)
        counts[view.seat] += held
        progress = self.award_progress(view, counts, counts[view.seat]+1, 3, view.army_award)
        if progress == 100:
            progress = 5
        return progress * (unaccounted/hidden) * 0.65**(held+1)

    def score(self, view, action, road_lengths=None):
        kind, args = action.kind, action.args
        if kind == "settlement":
            return 10 + self.site_value(view, args[0])
        if kind == "city":
            return 12 + self.site_value(view, args[0])
        if kind == "road":
            value = self.weights.expansion*self.road_value(view, args[0]) - 0.4
            if road_lengths is not None:
                value += self.weights.road_race*self.road_race_bonus(view, args[0], road_lengths)
            return value
        if kind == "buy":
            bonus = self.knight_purchase_bonus(view) if self.weights.army_race else 0
            return self.weights.development + self.weights.army_race*bonus
        if kind == "knight" and self.weights.army_race:
            bonus = self.award_progress(view, view.knights_played,
                                        view.knights_played[view.seat]+1, 3, view.army_award)
            return 18 + self.weights.army_race*bonus
        if kind in ("knight", "roads"):
            return 18
        if kind == "robber":
            tile, victim = args
            blocking = sum((level if owner != view.seat else -3*level)
                           for vertex in TILES[tile] if (building := view.buildings[vertex])
                           for owner, level in [building])
            if victim is None:
                return blocking
            value = blocking + 2 + view.scores[victim]/2
            if self.weights.robber_hand and self.tracker is not None:
                value += self.weights.robber_hand*self.steal_value(view, victim)
            return value
        if kind == "plenty":
            return 18 + self.hand_value(change(view.hand, take=args))
        if kind == "monopoly":
            resource, = args
            total = 19 - view.bank[resource] - view.hand[resource]
            return total - 1.5
        if kind == "bank":
            outgoing, incoming = args
            rate = bank_rate(view.board.ports, view.buildings, view.seat, outgoing)
            give = bundle([outgoing]*rate)
            return self.weights.trading * self.exchange_value(view, None, give, bundle([incoming]))
        return 0
