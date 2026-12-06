"""Scripted agents, batch simulation, and deterministic action replay."""
import argparse
import json
from pathlib import Path
from random import Random

from board import EDGES, INCIDENT, NEIGHBORS, TILES, TOUCHES
from simulator import Action, Game, bundle



class Bot:
    def __init__(self, seed):
        self.rng = Random(seed)
        self.last_offer = -1

    def site_value(self, view, site):
        tiles = TOUCHES[site]
        return (sum(6-abs(7-view.board.numbers[t]) for t in tiles if view.board.numbers[t])
                + len({view.board.resources[t] for t in tiles if view.board.numbers[t]}))

    def choose(self, view):
        actions = view.actions
        kinds = {a.kind for a in actions}
        hand = view.hand

        def best(kind, score):
            return max((a for a in actions if a.kind == kind),
                       key=lambda a: score(*a.args) + self.rng.random()/4)

        def road_value(edge):
            candidates = []
            for vertex in EDGES[edge]:
                if view.buildings[vertex] is None:
                    if all(view.buildings[n] is None for n in NEIGHBORS[vertex]):
                        candidates.append(self.site_value(view, vertex))
                    for road in INCIDENT[vertex]:
                        if view.roads[road] is None:
                            other = next(v for v in EDGES[road] if v != vertex)
                            if view.buildings[other] is None and all(
                                    view.buildings[n] is None for n in NEIGHBORS[other]):
                                candidates.append(self.site_value(view, other)/2)
            return max(candidates, default=0)

        if view.phase.startswith("setup"):
            if "settlement" in kinds:
                return best("settlement", lambda v: self.site_value(view, v))
            return best("road", road_value)
        if view.phase == "discard":
            remaining = list(hand)
            discarded = []
            for _ in range(sum(hand)//2):
                resource = max(range(5), key=lambda r: remaining[r])
                remaining[resource] -= 1
                discarded.append(resource)
            return Action("discard", bundle(discarded))
        if view.phase == "robber":
            return best("robber", lambda tile, victim:
                        (view.scores[victim]+2 if victim is not None else 0)
                        - 4*sum(b and b[0] == view.seat for b in
                                (view.buildings[v] for v in TILES[tile] if view.buildings[v])))
        if view.offer:
            if "confirm" in kinds or "cancel" in kinds:
                return Action("confirm" if "confirm" in kinds else "cancel")
            if "accept" in kinds and sum(view.offer.give) >= sum(view.offer.take):
                if self.rng.random() < 0.4:
                    return Action("accept")
                if view.offer.maker != view.seat and self.rng.random() < 0.2:
                    return Action("counter", (view.offer.maker, view.offer.take, view.offer.give))
            return Action("reject")
        for kind in ("knight", "roads", "skip", "roll"):
            if kind in kinds:
                return Action(kind)
        if "plenty" in kinds:
            return best("plenty", lambda *cards: sum(n/(1+h) for n, h in zip(cards, hand)))
        if "monopoly" in kinds:
            return best("monopoly", lambda r: -hand[r])
        for kind in ("city", "settlement", "buy"):
            if kind in kinds:
                return best(kind, self.empty_score if kind == "buy" else
                            lambda v: self.site_value(view, v))
        if "road" in kinds:
            road = best("road", road_value)
            if view.phase == "free_road" or road_value(*road.args) or hand[0]+hand[1] > 4:
                return road
        if "bank" in kinds:
            candidate = best("bank", lambda give, take: hand[give]-2*hand[take])
            give, take = candidate.args
            if hand[take] <= 1 and hand[give] >= 3:
                return candidate
        if "offer" in kinds and self.last_offer != view.turn:
            give = max(range(5), key=lambda r: hand[r])
            take = min(range(5), key=lambda r: hand[r])
            if hand[give] >= 2 and give != take:
                self.last_offer = view.turn
                return Action("offer", (None, bundle([give]), bundle([take])))
        return Action("end")

    @staticmethod
    def empty_score():
        return 0


class Simulation:
    def __init__(self, seed, bots, *, balanced=False, resource_observers=False):
        self.game = Game(seed, balanced=balanced)
        self.bots = bots
        self.resource_observers = resource_observers
        self.observers = [(seat, bot.observe) for seat, bot in enumerate(bots)
                          if hasattr(bot, "observe")]
        self.observer_seats = tuple(seat for seat, _ in self.observers)
        self.offsets = [0]*4
        self.actions = []

    def decision(self):
        seat = self.game.actor
        return self.bots[seat], self.game.view(self.offsets[seat])

    def advance(self, action):
        game = self.game
        event_start = len(game.events)
        self.offsets[game.actor] = event_start
        self.actions.append(action)
        game.step(action)
        game.check_invariants()
        if self.resource_observers:
            views = game.resource_views(event_start, self.observer_seats)
            for (_, observe), view in zip(self.observers, views):
                observe(view)
        else:
            for observer, observe in self.observers:
                observe(game.view(event_start, seat=observer))


def simulate(seed, *, balanced=False, limit=20000, bots=None, resource_observers=False):
    if bots is None:
        bots = [Bot(seed*4+seat) for seat in range(4)]
    simulation = Simulation(seed, bots, balanced=balanced, resource_observers=resource_observers)
    for _ in range(limit):
        bot, view = simulation.decision()
        simulation.advance(bot.choose(view))
        if simulation.game.winner is not None:
            break
    return simulation.game, simulation.actions


def freeze(value):
    return tuple(map(freeze, value)) if isinstance(value, list) else value


def replay(record):
    game = Game(record["seed"], balanced=record["balanced"])
    for kind, args in record["actions"]:
        game.step(Action(kind, freeze(args)))
        game.check_invariants()
    if game.winner != record["winner"]:
        raise ValueError("Replay winner differs")
    return game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        game = replay(json.loads(args.replay.read_text(encoding="utf-8")))
        print(f"Replay: winner={game.winner}, turns={game.turn+1}")
        return 0
    if args.games < 1 or (args.record and args.games != 1):
        parser.error("--games must be positive and --record requires one game")
    wins = [0]*4
    unfinished = []
    trades = 0
    for seed in range(args.seed, args.seed+args.games):
        game, actions = simulate(seed, balanced=args.balanced)
        trades += sum(event.kind == "trade" for event in game.events)
        if game.winner is None:
            unfinished.append(seed)
        else:
            wins[game.winner] += 1
        if args.record:
            args.record.write_text(json.dumps({
                "seed": seed, "balanced": args.balanced, "winner": game.winner,
                "actions": [(a.kind, a.args) for a in actions],
            }, indent=2), encoding="utf-8")
        if args.games == 1:
            print(f"Seed {seed}: winner={game.winner}, turns={game.turn+1}, actions={len(actions)}")
    print(f"Wins by seat: {wins}. Completed player trades: {trades}. Unfinished seeds: {unfinished}.")
    return int(bool(unfinished))


if __name__ == "__main__":
    raise SystemExit(main())
