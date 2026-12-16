"""Run replicated PPO matchups with seed-level results and checkpoint provenance."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns

import torch

from batched_ppo import simulate_batch
from road_policy import SettlementRoadOverrideBot
from run import simulate
from simulator import SEATS
from tournament import OPPONENTS, tournament_bots
from train_ppo import ROAD_WEIGHTS, evaluate_seed, evaluation_bot, evaluation_bots, evaluation_result, load_checkpoint
from weighted_bot import PLANNING_WEIGHTS, WeightedBot

MATCHUPS = {
    "original_vs_planning": ("original", "planning"),
    "trade_vs_planning": ("trade", "planning"),
    "original_vs_road": ("original", "road"),
    "trade_vs_road": ("trade", "road"),
    "trade_vs_original": ("trade", "original"),
}
ROAD_MATCHUPS = {
    "trade_road_vs_planning": ("trade_road", "planning"),
    "trade_road_vs_road": ("trade_road", "road"),
    "trade_road_vs_trade": ("trade_road", "trade"),
}
OPENING_MATCHUPS = {
    "opening_vs_planning": ("opening", "planning"),
    "opening_vs_road": ("opening", "road"),
    "opening_vs_trade_road": ("opening", "trade_road"),
}
BELIEF_MATCHUPS = {
    "belief_vs_planning": ("belief", "planning"),
    "belief_vs_road": ("belief", "road"),
    "belief_vs_opening": ("belief", "opening"),
}
MODELS = {}
SETTLEMENT_OVERRIDE = "settlement_road_override"


def initialize(checkpoints):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODELS.update({name: load_checkpoint(path).eval() for name, path in checkpoints.items()})


def evaluate_block(matchup, policies, seeds, batch_size=1, candidate_count=2):
    candidate, opponent = policies
    if opponent == "tournament":
        return matchup, evaluate_tournament(MODELS.get(candidate), seeds, batch_size,
                                            settlement_override=candidate == SETTLEMENT_OVERRIDE)
    model = MODELS[candidate]
    reference = MODELS.get(opponent)
    weights = ROAD_WEIGHTS if opponent == "road" else PLANNING_WEIGHTS
    return matchup, evaluate_policy(model, weights, reference, seeds, batch_size, candidate_count)


@torch.inference_mode()
def evaluate_policy(model, weights, reference, seeds, batch_size, candidate_count):
    if batch_size == 1:
        return {str(seed): evaluate_seed(model, weights, reference, seed, candidate_count)
                for seed in seeds}

    matches = (((seed, seats), seed, evaluation_bots(model, weights, reference, seed, seats))
               for seed in seeds for seats in combinations(SEATS, candidate_count))
    return evaluate_matches(matches, seeds, batch_size)


def tournament_candidate(model, seed, seat, *, settlement_override=False):
    bot_seed = seed*len(SEATS) + seat
    if model is None:
        return WeightedBot(bot_seed, seat, PLANNING_WEIGHTS)
    if settlement_override:
        return SettlementRoadOverrideBot(model, bot_seed, seat)
    return evaluation_bot(model, bot_seed, seat)


@torch.inference_mode()
def evaluate_tournament(model, seeds, batch_size, *, settlement_override=False):
    matches = (((seed, (seat,)), seed,
                tournament_bots(seed, seat, tournament_candidate(model, seed, seat,
                                                                settlement_override=settlement_override)))
               for seed in seeds for seat in SEATS)
    return evaluate_matches(matches, seeds, batch_size)


def evaluate_matches(matches, seeds, batch_size):
    results = {str(seed): [0, 0, 0] for seed in seeds}
    for (seed, seats), simulation in simulate_batch(matches, batch_size):
        row = results[str(seed)]
        won, completed, trades = evaluation_result(simulation.game, seats)
        row[0] += won
        row[1] += completed
        row[2] += trades
    return results


class DecisionTimer:
    def __init__(self, bot, elapsed):
        self.bot = bot
        self.elapsed = elapsed

    def observe(self, view):
        self.bot.observe(view)

    def choose(self, view):
        start = perf_counter_ns()
        action = self.bot.choose(view)
        self.elapsed.append(perf_counter_ns() - start)
        return action


@torch.inference_mode()
def time_tournament_decisions(model, seeds, *, settlement_override=False):
    """Measure candidate choose calls in serial games, excluding observation updates."""
    elapsed = []
    for seed in seeds:
        for seat in SEATS:
            candidate = tournament_candidate(model, seed, seat, settlement_override=settlement_override)
            bots = tournament_bots(seed, seat, DecisionTimer(candidate, elapsed))
            game, _ = simulate(seed, bots=bots, resource_observers=True)
            if game.winner is None:
                raise RuntimeError(f"Unfinished timing game: seed {seed}, seat {seat}")
    elapsed.sort()
    return {"decisions": len(elapsed), "median_ms": median(elapsed)/1e6,
            "p95_ms": elapsed[math.ceil(0.95*len(elapsed)) - 1]/1e6}


def summarize(results, games_per_seed=6):
    """Compute a normal interval from independent seeds and clustered games."""
    wins = sum(row[0] for row in results.values())
    completed = sum(row[1] for row in results.values())
    seeds = len(results)
    share = wins/completed
    residuals = sum((w - share*n)**2 for w, n, _ in results.values())
    half_width = 1.96*math.sqrt(seeds/(seeds-1)*residuals)/completed
    return {
        "wins": wins, "completed": completed, "unfinished": games_per_seed*seeds - completed,
        "win_share": share, "ci95": [max(0, share-half_width), min(1, share+half_width)],
    }


def paired_difference(candidate, control, games_per_seed):
    if candidate.keys() != control.keys():
        raise ValueError("Paired comparison requires identical board seeds")
    if any(rows[seed][1] != games_per_seed for rows in (candidate, control) for seed in rows):
        return {"clear_gain": False, "reason": "Incomplete seed rotations"}
    differences = [(candidate[seed][0] - control[seed][0])/games_per_seed for seed in candidate]
    count = len(differences)
    change = sum(differences)/count
    squared_errors = sum((difference - change)**2 for difference in differences)
    half_width = 1.96*math.sqrt(squared_errors/(count*(count-1)))
    return {"gain": change, "ci95": [change-half_width, change+half_width],
            "clear_gain": change-half_width > 0}


def save_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("checkpoints/imitation.pt"))
    parser.add_argument("--trade", type=Path, default=Path("checkpoints/imitation-trade.pt"))
    parser.add_argument("--road-checkpoint", type=Path)
    parser.add_argument("--opening-checkpoint", type=Path)
    parser.add_argument("--belief-checkpoint", type=Path)
    parser.add_argument("--stage", choices=("screen", "promotion"))
    parser.add_argument("--candidate-checkpoint", type=Path, action="append",
                        help="Repeat to compare several candidates with the same control")
    parser.add_argument("--control-checkpoint", type=Path,
                        help="Omit with the tournament lineup to use frozen planning as control")
    parser.add_argument("--weighted-opponent", choices=("planning", "road", "tournament"), default="planning")
    parser.add_argument("--settlement-road-override", action="store_true",
                        help="Add a tournament candidate that defers to planning on settlement-opening roads")
    parser.add_argument("--timing-seeds", type=int, default=0,
                        help="Time single decisions on this many boards from the tournament panel")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--candidate-seats", type=int, choices=(1, 2),
                        help="Use 1 for one candidate against three reference bots")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Concurrent games per worker (1 uses serial inference)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tournament_lineup = args.weighted_opponent == "tournament"
    if tournament_lineup and args.stage is None:
        parser.error("The tournament lineup requires --stage")
    if args.timing_seeds and not tournament_lineup:
        parser.error("Decision timing requires --weighted-opponent tournament")
    if args.settlement_road_override and (not tournament_lineup or len(args.candidate_checkpoint or ()) != 1):
        parser.error("The settlement-road override requires the tournament lineup and one candidate checkpoint")
    candidates = {}
    if args.stage is not None:
        if args.candidate_checkpoint is None or (args.control_checkpoint is None and not tournament_lineup):
            parser.error("Staged comparisons need --candidate-checkpoint and --control-checkpoint")
        if args.candidate_seats not in (None, 1):
            parser.error("Staged comparisons use one candidate seat")
        args.candidate_seats = 1
        if args.seeds is None and args.stage == "screen":
            args.seeds = 100
        opponent = args.weighted_opponent
        if len(args.candidate_checkpoint) == 1:
            candidates = {"candidate": args.candidate_checkpoint[0]}
        else:
            candidates = {f"candidate_{index}": path
                          for index, path in enumerate(args.candidate_checkpoint, start=1)}
        if args.settlement_road_override:
            candidates[SETTLEMENT_OVERRIDE] = candidates["candidate"]
        models = candidates.copy()
        if args.control_checkpoint is not None:
            models["control"] = args.control_checkpoint
        matchups = {f"{name}_vs_{opponent}": (name, opponent) for name in (*candidates, "control")}
        start_seed = 1100000 if args.stage == "screen" else 1200000
        if opponent == "road":
            start_seed += 10000
        elif tournament_lineup:
            start_seed += 20000
        label = args.candidate_checkpoint[0].stem if len(args.candidate_checkpoint) == 1 else "candidates"
        if args.settlement_road_override:
            label += "-settlement-road-override"
        report_name = f"{label}-{args.stage}-vs-{opponent}"
        fingerprints = {f"{name}_sha256": path for name, path in models.items()}
    elif args.belief_checkpoint is not None:
        matchups = BELIEF_MATCHUPS
        reference = args.opening_checkpoint or Path("checkpoints/imitation-trade-road-opening.pt")
        models = {"opening": reference, "belief": args.belief_checkpoint}
        start_seed, report_name = 1000000, "opponent-belief-benchmark"
        fingerprints = {"opening_sha256": reference, "belief_sha256": args.belief_checkpoint}
    elif args.opening_checkpoint is not None:
        matchups = OPENING_MATCHUPS
        reference = args.road_checkpoint or Path("checkpoints/imitation-trade-road.pt")
        models = {"trade_road": reference, "opening": args.opening_checkpoint}
        start_seed, report_name = 900000, "opening-benchmark"
        fingerprints = {"road_sha256": reference, "opening_sha256": args.opening_checkpoint}
    elif args.road_checkpoint is not None:
        matchups = ROAD_MATCHUPS
        models = {"trade": args.trade, "trade_road": args.road_checkpoint}
        start_seed, report_name = 800000, "road-benchmark"
        fingerprints = {"trade_sha256": args.trade, "road_sha256": args.road_checkpoint}
    else:
        matchups = MATCHUPS
        models = {"original": args.original, "trade": args.trade}
        start_seed, report_name = 700000, "trade-benchmark"
        fingerprints = {"original_sha256": args.original, "trade_sha256": args.trade}
    if args.candidate_seats is None:
        args.candidate_seats = 2
    games_per_seed = math.comb(len(SEATS), args.candidate_seats)
    if args.seeds is None:
        args.seeds = 3024 // games_per_seed
    if args.seed is None:
        legacy_offset = 10000 if args.stage is None and args.candidate_seats == 1 else 0
        args.seed = start_seed + legacy_offset
    if args.output is None:
        suffix = "-1v3" if args.candidate_seats == 1 else ""
        if args.batch_size > 1:
            suffix += f"-batch{args.batch_size}"
        args.output = Path("checkpoints") / (report_name + suffix + ".json")
    if args.seed < 0 or args.seeds < 2 or min(args.workers, args.batch_size) < 1:
        parser.error("Use a nonnegative seed, at least two seeds, and positive worker and batch sizes")
    if not 0 <= args.timing_seeds <= args.seeds:
        parser.error("--timing-seeds must be between zero and --seeds")
    configuration = {"seed": args.seed, "seeds": args.seeds}
    if args.batch_size > 1:
        configuration["batch_size"] = args.batch_size
    if args.candidate_seats != 2:
        configuration["candidate_seats"] = args.candidate_seats
    if args.stage is not None:
        configuration.update(stage=args.stage, weighted_opponent=args.weighted_opponent)
    if tournament_lineup:
        configuration["lineup"] = [{"bot": "scripted"} if weights is None else
                                   {"bot": "weighted", "weights": asdict(weights), "use_tracker": False}
                                   for weights in OPPONENTS]
        if args.control_checkpoint is None:
            configuration["control"] = {"bot": "weighted", "weights": asdict(PLANNING_WEIGHTS),
                                        "use_tracker": True}
    if args.timing_seeds:
        configuration["timing_seeds"] = args.timing_seeds
    if args.settlement_road_override:
        configuration["settlement_road_override"] = True
    configuration.update({key: sha256(path.read_bytes()).hexdigest()
                          for key, path in fingerprints.items()})
    if args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if report["configuration"] != configuration:
            parser.error("Existing report has different checkpoints or seeds. Choose another output.")
    else:
        report = {"configuration": configuration, "results": {name: {} for name in matchups}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = report["results"]
    jobs = [
        (name, [seed for seed in range(start, min(start + 12, args.seed + args.seeds))
                if str(seed) not in results[name]])
        for start in range(args.seed, args.seed + args.seeds, 12)
        for name in matchups
    ]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(models,)) as pool:
        futures = [pool.submit(evaluate_block, name, matchups[name], seeds,
                               args.batch_size, args.candidate_seats)
                   for name, seeds in jobs if seeds]
        for index, future in enumerate(as_completed(futures), start=1):
            name, block = future.result()
            results[name].update(block)
            save_report(args.output, report)
            if index % 10 == 0 or index == len(futures):
                print(f"Completed {sum(len(rows) for rows in results.values())}/"
                      f"{args.seeds*len(matchups)} seed matchups", flush=True)

    report["summary"] = {name: summarize(rows, games_per_seed) for name, rows in results.items()}
    if candidates:
        control_results = results[f"control_vs_{opponent}"]
        comparisons = {name: paired_difference(results[f"{name}_vs_{opponent}"],
                                                control_results, games_per_seed)
                       for name in candidates}
        if len(candidates) == 1:
            report["comparison"] = comparisons["candidate"]
        else:
            report["comparisons"] = comparisons
    if args.settlement_road_override:
        report["override_comparison"] = paired_difference(results[f"{SETTLEMENT_OVERRIDE}_vs_tournament"],
                                                          results["candidate_vs_tournament"], games_per_seed)
    save_report(args.output, report)
    for name, result in report["summary"].items():
        lower, upper = result["ci95"]
        print(f"{name}: {result['wins']}/{result['completed']} ({result['win_share']:.1%}), "
              f"95% CI {lower:.1%}-{upper:.1%}, unfinished {result['unfinished']}")
    if candidates:
        for name, comparison in comparisons.items():
            print_comparison(name, comparison)
    if args.settlement_road_override:
        print_comparison("Override vs. original graph", report["override_comparison"])
    if args.timing_seeds:
        if "timing" not in report:
            torch.set_num_threads(1)
            seeds = range(args.seed, args.seed + args.timing_seeds)
            report["timing"] = {}
            for name in (*candidates, "control"):
                model = load_checkpoint(models[name]).eval() if name in models else None
                report["timing"][name] = time_tournament_decisions(
                    model, seeds, settlement_override=name == SETTLEMENT_OVERRIDE)
            save_report(args.output, report)
        for name, timing in report["timing"].items():
            print(f"{name}: {timing['decisions']} single decisions, median {timing['median_ms']:.3f} ms, "
                  f"95th percentile {timing['p95_ms']:.3f} ms")
    print(f"This invocation took {perf_counter()-started:.1f}s; saved {args.output}")


def print_comparison(name, comparison):
    if "gain" in comparison:
        lower, upper = comparison["ci95"]
        print(f"{name}: paired win-share gain {100*comparison['gain']:+.1f} points "
              f"(95% CI {100*lower:+.1f} to {100*upper:+.1f})")
    else:
        print(f"{name}: {comparison['reason']}")
    print("Clear gain" if comparison["clear_gain"] else "No clear gain")


if __name__ == "__main__":
    main()
