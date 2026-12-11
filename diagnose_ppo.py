"""Compare a checkpoint's actual decisions with the road-aware teacher."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path

import torch

from ppo_beliefs import robber_details
from ppo_graph import action_nodes
from ppo_policy import KIND_INDEX, PpoBot
from run import simulate
from simulator import SEATS, longest_road
from strategy_policy import StrategicBot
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


class RobberAudit:
    def __init__(self):
        self.positions = 0
        self.tiles = 0
        self.candidate_value = 0.0
        self.reference_value = 0.0

    @torch.inference_mode()
    def compare(self, view, candidate, reference):
        if view.phase != "robber":
            return
        by_tile = defaultdict(list)
        for index, action in enumerate(view.actions):
            tile, victim = action.args
            if victim is not None:
                by_tile[tile].append(index)
        targets = [indices for indices in by_tile.values() if len(indices) > 1]
        if not targets:
            return

        self.positions += 1
        self.tiles += len(targets)
        value = torch.tensor([row[-1]*5 for row in robber_details(view, view.actions, candidate.tracker)])
        scores = []
        for bot in (candidate, reference):
            prepared = bot.prepare(view)
            kind = torch.tensor(KIND_INDEX["robber"])
            options, details = bot.detail_inputs(view, prepared, kind.item())
            if tuple(options) != view.actions:
                raise ValueError("Robber audit requires identical action ordering")
            embedding, nodes = bot.model.encode(prepared.state)
            node_indices = action_nodes(options) if nodes is not None else None
            logits = bot.model.detail_distribution(embedding, kind, details,
                                                   nodes=nodes, node_indices=node_indices).logits
            scores.append(sum(torch.dot(logits[indices].softmax(0), value[indices]).item()
                              for indices in targets))
        self.candidate_value += scores[0]
        self.reference_value += scores[1]

    def report(self):
        print(f"Robber target audit: {self.tiles} multi-victim tiles across {self.positions} positions")
        if self.tiles:
            print(f"  Mean expected build progress from a steal: "
                  f"candidate {self.candidate_value/self.tiles:.4f}, "
                  f"reference {self.reference_value/self.tiles:.4f}")


class AuditedBot(StrategicBot):
    def __init__(self, model, seed, seat, audit, *, robber_audit=None, reference=None):
        super().__init__(model, seed, seat)
        self.teacher = WeightedBot(seed, seat, ROAD_WEIGHTS)
        self.teacher.tracker = self.tracker
        self.audit = audit
        self.robber_audit = robber_audit
        self.reference = PpoBot(reference, seed, seat) if reference is not None else None
        if self.reference is not None:
            self.reference.tracker = self.tracker

    def choose(self, view):
        self.teacher.last_offer = self.last_offer
        actual = super().choose(view)
        preferred = self.teacher.choose(view)
        self.audit.compare(view, actual, preferred, self.teacher)
        if self.robber_audit is not None:
            self.robber_audit.compare(view, self, self.reference)
        return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=420000)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--candidate-seats", type=int, choices=(1, 2), default=2)
    parser.add_argument("--robber-reference", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.seeds < 1:
        parser.error("Use a nonnegative starting seed and at least one seed")
    torch.set_num_threads(1)
    model = load_checkpoint(args.checkpoint).eval()
    audit = DecisionAudit()
    reference = load_checkpoint(args.robber_reference).eval() if args.robber_reference else None
    robber_audit = RobberAudit() if reference is not None else None
    wins = 0
    for seed in range(args.seed, args.seed + args.seeds):
        for seats in combinations(SEATS, args.candidate_seats):
            bots = [AuditedBot(model, seed*4+seat, seat, audit, robber_audit=robber_audit,
                               reference=reference) if seat in seats
                    else WeightedBot(seed*4+seat, seat, PLANNING_WEIGHTS) for seat in SEATS]
            game, _ = simulate(seed, bots=bots)
            if game.winner is None:
                raise RuntimeError(f"Unfinished audit game on seed {seed}, seats {seats}")
            wins += game.winner in seats
    print(f"Checkpoint wins: {wins}/{comb(len(SEATS), args.candidate_seats)*args.seeds}")
    audit.report()
    if robber_audit is not None:
        robber_audit.report()


if __name__ == "__main__":
    main()
