"""Run replicated PPO matchups with seed-level results and checkpoint provenance."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from batched_ppo import simulate_batch
from simulator import SEATS
from train_ppo import ROAD_WEIGHTS, evaluate_seed, evaluation_bots, evaluation_result, load_checkpoint
from weighted_bot import PLANNING_WEIGHTS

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
STAGED_MATCHUPS = {
    "candidate_vs_planning": ("candidate", "planning"),
    "control_vs_planning": ("control", "planning"),
    "candidate_vs_road": ("candidate", "road"),
    "control_vs_road": ("control", "road"),
}
ALL_MATCHUPS = MATCHUPS | ROAD_MATCHUPS | OPENING_MATCHUPS | BELIEF_MATCHUPS | STAGED_MATCHUPS
MODELS = {}


def initialize(checkpoints):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODELS.update({name: load_checkpoint(path).eval() for name, path in checkpoints.items()})


def evaluate_block(matchup, seeds, batch_size=1, candidate_count=2):
    candidate, opponent = ALL_MATCHUPS[matchup]
    model = MODELS[candidate]
    reference = MODELS.get(opponent)
    weights = ROAD_WEIGHTS if opponent == "road" else PLANNING_WEIGHTS
    with torch.inference_mode():
        if batch_size == 1:
            return matchup, {str(seed): evaluate_seed(model, weights, reference, seed, candidate_count)
                             for seed in seeds}

        matches = (((seed, seats), seed, evaluation_bots(model, weights, reference, seed, seats))
                   for seed in seeds for seats in combinations(SEATS, candidate_count))
        results = {str(seed): [0, 0, 0] for seed in seeds}
        for (seed, seats), simulation in simulate_batch(matches, batch_size):
            row = results[str(seed)]
            won, completed, trades = evaluation_result(simulation.game, seats)
            row[0] += won
            row[1] += completed
            row[2] += trades
        return matchup, results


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
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--control-checkpoint", type=Path)
    parser.add_argument("--weighted-opponent", choices=("planning", "road"), default="planning")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--candidate-seats", type=int, choices=(1, 2),
                        help="Use 1 for one candidate against three reference bots")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Concurrent games per worker (1 uses serial inference)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage is not None:
        if args.candidate_checkpoint is None or args.control_checkpoint is None:
            parser.error("Staged comparisons need --candidate-checkpoint and --control-checkpoint")
        if args.candidate_seats not in (None, 1):
            parser.error("Staged comparisons use one candidate seat")
        args.candidate_seats = 1
        if args.seeds is None and args.stage == "screen":
            args.seeds = 100
        opponent = args.weighted_opponent
        matchups = {name: pair for name, pair in STAGED_MATCHUPS.items() if pair[1] == opponent}
        models = {"candidate": args.candidate_checkpoint, "control": args.control_checkpoint}
        start_seed = 1100000 if args.stage == "screen" else 1200000
        if opponent == "road":
            start_seed += 10000
        report_name = f"{args.candidate_checkpoint.stem}-{args.stage}-vs-{opponent}"
        fingerprints = {"candidate_sha256": args.candidate_checkpoint,
                        "control_sha256": args.control_checkpoint}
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
    configuration = {"seed": args.seed, "seeds": args.seeds}
    if args.batch_size > 1:
        configuration["batch_size"] = args.batch_size
    if args.candidate_seats != 2:
        configuration["candidate_seats"] = args.candidate_seats
    if args.stage is not None:
        configuration.update(stage=args.stage, weighted_opponent=args.weighted_opponent)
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
        futures = [pool.submit(evaluate_block, name, seeds, args.batch_size, args.candidate_seats)
                   for name, seeds in jobs if seeds]
        for index, future in enumerate(as_completed(futures), start=1):
            name, block = future.result()
            results[name].update(block)
            save_report(args.output, report)
            if index % 10 == 0 or index == len(futures):
                print(f"Completed {sum(len(rows) for rows in results.values())}/"
                      f"{args.seeds*len(matchups)} seed matchups", flush=True)

    report["summary"] = {name: summarize(rows, games_per_seed) for name, rows in results.items()}
    if args.stage is not None:
        report["comparison"] = paired_difference(results[f"candidate_vs_{opponent}"],
                                                 results[f"control_vs_{opponent}"], games_per_seed)
    save_report(args.output, report)
    for name, result in report["summary"].items():
        lower, upper = result["ci95"]
        print(f"{name}: {result['wins']}/{result['completed']} ({result['win_share']:.1%}), "
              f"95% CI {lower:.1%}-{upper:.1%}, unfinished {result['unfinished']}")
    if args.stage is not None:
        comparison = report["comparison"]
        if "gain" in comparison:
            lower, upper = comparison["ci95"]
            print(f"Paired win-share gain: {100*comparison['gain']:+.1f} points "
                  f"(95% CI {100*lower:+.1f} to {100*upper:+.1f})")
        else:
            print(comparison["reason"])
        print("Clear gain" if comparison["clear_gain"] else "No clear gain")
    print(f"This invocation took {perf_counter()-started:.1f}s; saved {args.output}")


if __name__ == "__main__":
    main()
