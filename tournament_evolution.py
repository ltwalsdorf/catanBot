"""Select sparse policy mutations in four-player tournaments and benchmark the lineage."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from batched_ppo import simulate_batch
from benchmark_ppo import evaluate_policy, initialize, paired_difference, save_report, summarize
from ppo_policy import PpoBot
from run import simulate
from simulator import SEATS
from train_ppo import batch_distributions, evaluation_bots, load_checkpoint, save_checkpoint
from weighted_bot import PLANNING_WEIGHTS


@lru_cache(maxsize=1)
def checkpoint_model(checkpoint):
    return load_checkpoint(checkpoint).eval()


def checkpoint_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def evaluate_baseline(checkpoint, seeds, batch_size):
    return evaluate_policy(checkpoint_model(checkpoint), PLANNING_WEIGHTS, None, seeds, batch_size, 1)


def weight_changes(model, seed):
    eligible = [(name, weight) for name, weight in model.named_parameters()
                if name.endswith(".weight") and not name.startswith("value.")]
    rng = Random(seed)
    offsets = sorted(rng.sample(range(sum(weight.numel() for _, weight in eligible)), 3))
    changes = []
    start = 0
    for name, weight in eligible:
        end = start + weight.numel()
        for offset in offsets:
            if start <= offset < end:
                rms = weight.detach().square().mean().sqrt().item()
                changes.append((name, offset - start, (rms or 1 / weight.shape[-1]**0.5) * rng.gauss(0, 1)))
        start = end
    return tuple(changes)


@torch.no_grad()
def mutate_weights(parent, changes, scale):
    model = deepcopy(parent)
    parameters = dict(model.named_parameters())
    for name, index, delta in changes:
        weight = parameters[name].view(-1)
        weight[index].add_(scale * delta)
    return model


@torch.inference_mode()
def probabilities(model, samples):
    _, kinds, details, _, _ = batch_distributions(model, samples)
    return kinds.probs, details.probs


def calibrate_mutations(parent, first_mutation_seed):
    samples = []
    for seat, seed in enumerate((1730000, 1730001)):
        bots = evaluation_bots(parent, PLANNING_WEIGHTS, None, seed, (seat,))
        bots[seat].samples = []
        simulate(seed, bots=bots, resource_observers=True)
        samples.extend(bots[seat].samples)

    original = probabilities(parent, samples)
    mutations, effects = [], []
    for seed in range(first_mutation_seed, first_mutation_seed + 3):
        changes = weight_changes(parent, seed)
        for scale in (1, 4, 16, 64):
            model = mutate_weights(parent, changes, scale)
            distributions = probabilities(model, samples)
            deltas = [0.5 * (old - new).abs().sum(dim=-1) for old, new in zip(original, distributions)]
            shifts = torch.maximum(*deltas)
            effect = shifts.topk(max(1, len(samples) // 10)).values.mean().item()
            if effect >= 0.01:
                break
        mutations.append((changes, scale))
        effects.append(effect)
    return tuple(mutations), effects


@lru_cache(maxsize=1)
def tournament_models(checkpoint, mutations):
    parent = checkpoint_model(checkpoint)
    return (parent, *(mutate_weights(parent, changes, scale) for changes, scale in mutations))


def rotated_lineups(seed):
    lineup = list(SEATS)
    Random(seed).shuffle(lineup)
    return [lineup[rotation:] + lineup[:rotation] for rotation in SEATS]


def evaluate_tournament(checkpoint, mutations, seeds, batch_size):
    models = tournament_models(checkpoint, mutations)
    matches = (((seed, lineup), seed, [PpoBot(models[index], seed * len(SEATS) + seat, seat)
                                      for seat, index in enumerate(lineup)])
               for seed in seeds for lineup in rotated_lineups(seed))
    results = {str(seed): [0] * len(SEATS) for seed in seeds}
    for (seed, lineup), simulation in simulate_batch(matches, batch_size):
        if simulation.game.winner is not None:
            results[str(seed)][lineup[simulation.game.winner]] += 1
    return results


def collect_panel(pool, output, config, evaluate, arguments, *, completed):
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report["configuration"] != config:
            raise ValueError(f"Saved report has a different configuration: {output}")
    else:
        report = {"configuration": config, "results": {}}
    rows = report["results"]
    expected = range(config["seed"], config["seed"] + config["seeds"])
    pending = [seed for seed in expected if str(seed) not in rows]
    jobs = [pool.submit(evaluate, *arguments, pending[start:start + 12], config["batch_size"])
            for start in range(0, len(pending), 12)]
    games = len(expected) * len(SEATS)
    print(f"{output.stem}: {games:,} games across {len(expected)} boards", flush=True)
    for count, job in enumerate(as_completed(jobs), start=1):
        block = job.result()
        if any(completed(row) != len(SEATS) for row in block.values()):
            raise RuntimeError(f"Incomplete seat rotations in {output.stem}")
        rows.update(block)
        save_report(output, report)
        if count % 6 == 0 or count == len(jobs):
            print(f"{output.stem}: {len(rows) * len(SEATS):,}/{games:,} games finished", flush=True)
    if rows.keys() != {str(seed) for seed in expected} or any(completed(row) != len(SEATS)
                                                              for row in rows.values()):
        raise RuntimeError(f"Invalid results for {output.stem}")
    return report


def benchmark(pool, checkpoint, output, seed, seeds, batch_size):
    config = {"seed": seed, "seeds": seeds, "batch_size": batch_size,
              "candidate_seats": 1, "opponent": "planning", "checkpoint_sha256": checkpoint_digest(checkpoint)}
    report = collect_panel(pool, output, config, evaluate_baseline, (checkpoint,), completed=lambda row: row[1])
    result = report["summary"] = summarize(report["results"], len(SEATS))
    save_report(output, report)
    print(f"{output.stem}: {result['wins']}/{result['completed']} wins ({result['win_share']:.2%})", flush=True)
    return report


def run_generation(pool, parent, args, number):
    output = args.output_directory / f"generation-{number:02d}.pt"
    report_path = output.with_suffix(".json")
    first_mutation_seed = 1690000 + (number - 1) * 3
    config = {"generation": number, "seed": 1710000 + (number - 1) * args.seeds,
              "seeds": args.seeds, "batch_size": args.batch_size, "mutation_seed": first_mutation_seed,
              "parent_sha256": checkpoint_digest(parent)}
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous["configuration"] != config:
            raise ValueError(f"Saved report has a different configuration: {report_path}")
        if "checkpoint_sha256" in previous:
            if checkpoint_digest(output) != previous["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint disagrees with its report: {output}")
            print(f"{output.stem}: resumed, win counts {previous['wins']}", flush=True)
            return output

    parent_model = checkpoint_model(parent)
    mutations, effects = calibrate_mutations(parent_model, first_mutation_seed)
    print(f"{output.stem}: mutation scales {[scale for _, scale in mutations]}, "
          f"policy changes {[round(effect, 4) for effect in effects]}", flush=True)
    report = collect_panel(pool, report_path, config, evaluate_tournament, (parent, mutations), completed=sum)
    wins = [sum(row[index] for row in report["results"].values()) for index in SEATS]
    winner = max(SEATS, key=wins.__getitem__)
    model = tournament_models(parent, mutations)[winner]
    if output.exists():
        previous_weights = load_checkpoint(output).state_dict()
        if any(not torch.equal(previous_weights[name], weight) for name, weight in model.state_dict().items()):
            raise ValueError(f"Existing checkpoint has different weights: {output}")
    else:
        with TemporaryDirectory(dir=output.parent, prefix=f"{output.stem}-") as temporary:
            staged = Path(temporary) / output.name
            if winner == 0:
                copyfile(parent, staged)
            else:
                save_checkpoint(model, staged)
            staged.rename(output)
    report.update(wins=wins, winner=winner, mutations=mutations, probability_shifts=effects,
                  checkpoint_sha256=checkpoint_digest(output))
    save_report(report_path, report)
    label = f"challenger {winner}" if winner else "parent"
    print(f"{output.stem}: win counts {wins}, kept {label}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--generations", type=int, default=10, help="Use 0 for the opening benchmark only")
    parser.add_argument("--seeds", type=int, default=250, help="Board seeds per panel, with four rotations each")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.seeds < 2 or min(args.workers, args.batch_size) < 1 or args.generations < 0:
        parser.error("Use at least two seeds, positive workers and batch size, and nonnegative generations")

    torch.set_num_threads(1)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    directory = args.output_directory
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=({},)) as pool:
        benchmark(pool, args.parent, directory / "opening.json", 1700000, args.seeds, args.batch_size)
        if args.generations == 0:
            return
        parent = args.parent
        for number in range(1, args.generations + 1):
            parent = run_generation(pool, parent, args, number)
        final_seed = max(1720000, 1710000 + args.generations * args.seeds)
        final = benchmark(pool, parent, directory / "final.json", final_seed, args.seeds, args.batch_size)
        control = benchmark(pool, args.parent, directory / "matched-opening.json", final_seed,
                            args.seeds, args.batch_size)
        comparison = paired_difference(final["results"], control["results"], len(SEATS))
        final["comparison"] = comparison
        save_report(directory / "final.json", final)
        lo, hi = (100 * bound for bound in comparison["ci95"])
        print(f"Paired change: {100 * comparison['gain']:+.2f} pp (95% CI {lo:+.2f} to {hi:+.2f} pp)", flush=True)


if __name__ == "__main__":
    main()
