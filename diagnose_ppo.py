"""Compare a checkpoint's actual decisions with the road-aware teacher."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch

from ppo_policy import PpoBot
from run import simulate
from simulator import SEATS, longest_road
from train_ppo import ROAD_WEIGHTS, load_checkpoint
from weighted_bot import PLANNING_WEIGHTS, WeightedBot


class DecisionAudit:
    def __init__(self):
        self.counts = Counter()
        self.gaps = Counter()
        self.main_neural = Counter()
        self.main_teacher = Counter()

    def compare(self, view, actual, preferred, teacher):
        if actual == preferred:
            self.counts["exact matches"] += 1
        if actual.kind == preferred.kind:
            self.counts["type matches"] += 1
        self.counts["decisions"] += 1
        if view.phase == "setup_settlement":
            self.counts["opening settlements"] += 1
            self.gaps["opening site score"] += (
                teacher.site_value(view, preferred.args[0]) - teacher.site_value(view, actual.args[0]))
        elif view.phase == "main" and view.offer is None:
            self.main_neural[actual.kind] += 1
            self.main_teacher[preferred.kind] += 1
            if preferred.kind in ("city", "settlement") and actual.kind != preferred.kind:
                self.counts["missed teacher build"] += 1
            if actual.kind == "road":
                lengths = tuple(longest_road(view.buildings, view.roads, seat) for seat in SEATS)
                if teacher.score(view, actual, lengths) <= 0:
                    self.counts["roads with no positive teacher score"] += 1
                if preferred.kind == "road":
                    self.counts["shared road choices"] += 1
                    self.gaps["shared road score"] += (teacher.score(view, preferred, lengths)
                                                       - teacher.score(view, actual, lengths))
            if actual.kind == "offer":
                rival, give, take = actual.args
                if teacher.exchange_value(view, rival, give, take) <= 0:
                    self.counts["offers with nonpositive build value"] += 1
                if teacher.tracker.afford_probability(rival, take) == 0:
                    self.counts["offers with zero estimated affordability"] += 1

    def report(self):
        print(f"{self.counts['exact matches']}/{self.counts['decisions']} exact agreements, "
              f"{self.counts['type matches']} type agreements")
        print("Main-turn choices (neural / teacher)")
        for kind in ("settlement", "city", "road", "buy", "bank", "offer", "end"):
            print(f"  {kind}: {self.main_neural[kind]} / {self.main_teacher[kind]}")
        for key in ("missed teacher build", "roads with no positive teacher score",
                    "offers with nonpositive build value", "offers with zero estimated affordability"):
            print(f"{key}: {self.counts[key]}")
        for key, denominator in (("opening site score", "opening settlements"),
                                 ("shared road score", "shared road choices")):
            total = self.counts[denominator]
            if total:
                print(f"{key} mean teacher advantage: {self.gaps[key]/total:.3f} ({total} decisions)")


class AuditedBot(PpoBot):
    def __init__(self, model, seed, seat, audit):
        super().__init__(model, seed, seat)
        self.teacher = WeightedBot(seed, seat, ROAD_WEIGHTS)
        self.teacher.tracker = self.tracker
        self.audit = audit

    def choose(self, view):
        self.teacher.last_offer = self.last_offer
        actual = super().choose(view)
        preferred = self.teacher.choose(view)
        self.audit.compare(view, actual, preferred, self.teacher)
        return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=420000)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    if args.seed < 0 or args.seeds < 1:
        parser.error("Use a nonnegative starting seed and at least one seed")
    torch.set_num_threads(1)
    model = load_checkpoint(args.checkpoint).eval()
    audit = DecisionAudit()
    wins = 0
    for seed in range(args.seed, args.seed + args.seeds):
        for seats in combinations(SEATS, 2):
            bots = [AuditedBot(model, seed*4+seat, seat, audit) if seat in seats
                    else WeightedBot(seed*4+seat, seat, PLANNING_WEIGHTS) for seat in SEATS]
            game, _ = simulate(seed, bots=bots)
            if game.winner is None:
                raise RuntimeError(f"Unfinished audit game on seed {seed}, seats {seats}")
            wins += game.winner in seats
    print(f"Checkpoint wins: {wins}/{6*args.seeds}")
    audit.report()


if __name__ == "__main__":
    main()
