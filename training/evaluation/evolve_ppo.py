"""Update a Catan policy from paired weight perturbations and simulated wins."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmark_ppo import evaluate_policy, initialize, save_report
from mutate_ppo import mutate_policy, policy_noise
from simulator import SEATS
from train_ppo import load_checkpoint, save_checkpoint
from weighted_bot import PLANNING_WEIGHTS


@lru_cache(maxsize=1)
def parent_model(checkpoint):
    return load_checkpoint(checkpoint).eval()


def evaluate_mutation(checkpoint, noise_seed, scale, seeds, batch_size):
    model = mutate_policy(parent_model(checkpoint), scale, noise_seed)
    return evaluate_policy(model, PLANNING_WEIGHTS, None, seeds, batch_size, 1)


@torch.no_grad()
def update_policy(parent, win_differences, scale, learning_rate):
    model = deepcopy(parent)
    parameters = dict(model.named_parameters())
    factor = learning_rate / (2 * scale * len(win_differences))
    for noise_seed, difference in win_differences.items():
        for name, noise, rms in policy_noise(parent, noise_seed):
            parameters[name].add_(noise, alpha=factor * difference * rms)
    return model


def checkpoint_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run_round(pool, parent, args, number):
    output = args.output_directory / f"round-{number}.pt"
    report_file = output.with_suffix(".json")
    first_seed = args.seed + (number - 1) * args.seeds
    board_seeds = range(first_seed, first_seed + args.seeds)
    first_noise = args.mutation_seed + (number - 1) * args.pairs
    noise_seeds = range(first_noise, first_noise + args.pairs)
    directions = {f"{seed}{sign:+d}": (seed, sign) for seed in noise_seeds for sign in (1, -1)}
    config = {
        "round": number, "seed": first_seed, "seeds": args.seeds, "pairs": args.pairs,
        "mutation_seed": first_noise, "mutation_scale": args.mutation_scale,
        "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "candidate_seats": 1, "weighted_opponent": "planning",
        "parent_sha256": checkpoint_digest(parent),
    }
    if report_file.exists():
        report = json.loads(report_file.read_text(encoding="utf-8"))
        if report["configuration"] != config:
            raise ValueError(f"Existing report has a different configuration: {report_file}")
        if "checkpoint_sha256" in report:
            if checkpoint_digest(output) != report["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint does not match the completed report: {output}")
            print(f"Round {number}: resumed from {output}", flush=True)
            return output
    else:
        report = {"configuration": config, "results": {key: {} for key in directions}}

    results = report["results"]
    # Each job scores two to four batches, leaving enough jobs to keep workers busy.
    seeds_per_job = max(1, args.batch_size)
    jobs = {}
    for start in range(0, len(board_seeds), seeds_per_job):
        for key, (noise_seed, sign) in directions.items():
            remaining = [seed for seed in board_seeds[start:start + seeds_per_job]
                         if str(seed) not in results[key]]
            if remaining:
                job = pool.submit(evaluate_mutation, parent, noise_seed, sign * args.mutation_scale,
                                  remaining, args.batch_size)
                jobs[job] = key

    total_games = len(directions) * len(board_seeds) * len(SEATS)
    print(f"Round {number}: evaluating {len(directions)} mutations on {len(board_seeds)} boards "
          f"({total_games:,} games)", flush=True)
    for index, job in enumerate(as_completed(jobs), 1):
        block = job.result()
        if any(row[1] != len(SEATS) for row in block.values()):
            raise RuntimeError(f"Incomplete seat rotations in round {number}, mutation {jobs[job]}")
        results[jobs[job]].update(block)
        save_report(report_file, report)
        if index % 6 == 0 or index == len(jobs):
            games = len(SEATS) * sum(len(rows) for rows in results.values())
            print(f"Round {number}: {games:,}/{total_games:,} games completed", flush=True)

    games_per_mutation = len(board_seeds) * len(SEATS)
    wins = {key: sum(row[0] for row in rows.values()) for key, rows in results.items()}
    differences = {seed: (wins[f"{seed}+1"] - wins[f"{seed}-1"]) / games_per_mutation
                   for seed in noise_seeds}
    model = update_policy(parent_model(parent), differences, args.mutation_scale, args.learning_rate)
    if output.exists():
        previous = load_checkpoint(output).state_dict()
        if any(not torch.equal(previous[name], tensor) for name, tensor in model.state_dict().items()):
            raise ValueError(f"Existing checkpoint has different weights: {output}")
    else:
        with TemporaryDirectory(dir=output.parent, prefix=f"round-{number}-") as temporary:
            staged = Path(temporary) / output.name
            save_checkpoint(model, staged)
            staged.rename(output)
    report.update(wins=wins, completed=total_games, paired_win_differences=differences,
                  checkpoint_sha256=checkpoint_digest(output))
    save_report(report_file, report)
    print(f"Round {number}: saved updated checkpoint {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=32, help="Board seeds per round")
    parser.add_argument("--seed", type=int, default=1600000, help="First board seed")
    parser.add_argument("--mutation-seed", type=int, default=1599000)
    parser.add_argument("--mutation-scale", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if min(args.rounds, args.pairs, args.seeds, args.workers, args.batch_size) < 1:
        parser.error("Rounds, pairs, seeds, workers and batch size must be positive")
    if min(args.seed, args.mutation_seed) < 0:
        parser.error("Board and mutation seeds must be nonnegative")
    if any(not math.isfinite(rate) or rate <= 0 for rate in (args.mutation_scale, args.learning_rate)):
        parser.error("Mutation scale and learning rate must be finite and positive")

    torch.set_num_threads(1)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    parent = args.parent
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=({},)) as pool:
        for number in range(1, args.rounds + 1):
            parent = run_round(pool, parent, args, number)


if __name__ == "__main__":
    main()
