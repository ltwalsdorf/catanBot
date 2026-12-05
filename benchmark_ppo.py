"""Run replicated PPO matchups with seed-level results and checkpoint provenance."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from train_ppo import ROAD_WEIGHTS, evaluate_seed, load_checkpoint
from weighted_bot import PLANNING_WEIGHTS

MATCHUPS = {
    "original_vs_planning": ("original", "planning"),
    "trade_vs_planning": ("trade", "planning"),
    "original_vs_road": ("original", "road"),
    "trade_vs_road": ("trade", "road"),
    "trade_vs_original": ("trade", "original"),
}
MODELS = {}


def initialize(original, trade):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODELS["original"] = load_checkpoint(original).eval()
    MODELS["trade"] = load_checkpoint(trade).eval()


def evaluate_block(matchup, seeds):
    candidate, opponent = MATCHUPS[matchup]
    weights = ROAD_WEIGHTS if opponent == "road" else PLANNING_WEIGHTS
    with torch.inference_mode():
        return matchup, {
            str(seed): evaluate_seed(MODELS[candidate], weights, MODELS.get(opponent), seed)
            for seed in seeds
        }


def summarize(results):
    """Compute a normal interval from independent seeds and clustered games."""
    wins = sum(row[0] for row in results.values())
    completed = sum(row[1] for row in results.values())
    seeds = len(results)
    share = wins/completed
    residuals = sum((w - share*n)**2 for w, n, _ in results.values())
    half_width = 1.96*math.sqrt(seeds/(seeds-1)*residuals)/completed
    return {
        "wins": wins, "completed": completed, "unfinished": 6*seeds - completed,
        "win_share": share, "ci95": [max(0, share-half_width), min(1, share+half_width)],
    }


def save_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("checkpoints/imitation.pt"))
    parser.add_argument("--trade", type=Path, default=Path("checkpoints/imitation-trade.pt"))
    parser.add_argument("--seed", type=int, default=700000)
    parser.add_argument("--seeds", type=int, default=504)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/trade-benchmark.json"))
    args = parser.parse_args()
    if args.seed < 0 or args.seeds < 2 or args.workers < 1:
        parser.error("Use a nonnegative seed, at least two seeds, and at least one worker")
    configuration = {
        "seed": args.seed, "seeds": args.seeds,
        "original_sha256": sha256(args.original.read_bytes()).hexdigest(),
        "trade_sha256": sha256(args.trade.read_bytes()).hexdigest(),
    }
    if args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if report["configuration"] != configuration:
            parser.error("Existing report has different checkpoints or seeds. Choose another output.")
    else:
        report = {"configuration": configuration, "results": {name: {} for name in MATCHUPS}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = report["results"]
    jobs = [
        (name, [seed for seed in range(start, min(start + 12, args.seed + args.seeds))
                if str(seed) not in results[name]])
        for start in range(args.seed, args.seed + args.seeds, 12)
        for name in MATCHUPS
    ]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.original, args.trade)) as pool:
        futures = [pool.submit(evaluate_block, name, seeds) for name, seeds in jobs if seeds]
        for index, future in enumerate(as_completed(futures), start=1):
            name, block = future.result()
            results[name].update(block)
            save_report(args.output, report)
            if index % 10 == 0 or index == len(futures):
                print(f"Completed {sum(len(rows) for rows in results.values())}/"
                      f"{args.seeds*len(MATCHUPS)} seed matchups", flush=True)

    report["summary"] = {name: summarize(rows) for name, rows in results.items()}
    save_report(args.output, report)
    for name, result in report["summary"].items():
        lower, upper = result["ci95"]
        print(f"{name}: {result['wins']}/{result['completed']} ({result['win_share']:.1%}), "
              f"95% CI {lower:.1%}-{upper:.1%}, unfinished {result['unfinished']}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
