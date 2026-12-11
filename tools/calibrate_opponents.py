#!/usr/bin/env python3
"""Rank the catanBot browser catalog on one reproducible, seat-rotated panel.

Uses the deployed simulator, policy settings and browser-portable checkpoints, not
a tournament-specific agent or synthetic wins. Work files can resume and expand.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from time import perf_counter

PLANNING = "planning"
ROTATIONS = 4

def init_worker(repo):
    global REPO, CATALOG
    REPO = Path(repo)
    sys.path.insert(0, str(REPO / "runtime"))
    CATALOG = {item["id"]: item for item in json.loads((REPO / "bots.json").read_text())}

@lru_cache(None)
def learned_constructor(bot_id):
    filename = REPO / CATALOG[bot_id]["path"]
    if filename.suffix == ".json":
        from planning_v2 import LearnedPlanningBot, parameters
        data = json.loads(filename.read_text())
        if data["architecture"] != "planning-v2":
            raise ValueError(f"Unknown checkpoint architecture: {filename}")
        return LearnedPlanningBot, parameters(data["parameters"])
    if "ppo_policy" not in sys.modules:
        from browser_tensor import install
        install()
    from browser_checkpoint import load_model
    from ppo_policy import PpoBot
    from strategy_policy import StrategicBot
    model = load_model(filename.read_bytes())
    return StrategicBot if hasattr(model, "action_reranker") else PpoBot, model

def create_bot(bot_id, board_seed, seat):
    from browser_game import BASELINE_BY_ID
    from run import Bot
    from weighted_bot import WeightedBot
    bot_seed = board_seed * 4 + seat
    if bot_id in BASELINE_BY_ID:
        _, _, _, weights, tracked = BASELINE_BY_ID[bot_id]
        return Bot(bot_seed) if weights is None else WeightedBot(bot_seed, seat, weights, use_tracker=tracked)
    cls, weights = learned_constructor(bot_id)
    if CATALOG[bot_id]["path"].endswith(".json"):
        return cls(bot_seed, seat, weights)
    return cls(weights, bot_seed, seat)

def evaluate_bot(bot_id, boards, limit):
    from run import simulate
    then = perf_counter()
    wins = []
    for seed in boards:
        results = []
        for chosen_seat in range(ROTATIONS):
            bots = [create_bot(bot_id if seat == chosen_seat else PLANNING, seed, seat)
                    for seat in range(ROTATIONS)]
            game, actions = simulate(seed, limit=limit, bots=bots, resource_observers=True)
            if game.winner is None:
                raise RuntimeError(f"No winner on board {seed}, {bot_id} in seat {chosen_seat} after {len(actions)} actions")
            results.append(int(game.winner == chosen_seat))
        wins.append((seed, sum(results)))
    return bot_id, wins, perf_counter() - then

def json_write(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)

def argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2183000000)
    p.add_argument("--boards", type=int, default=48)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bots", nargs="+", help="Only for throughput checks; output labels the resulting subset")
    p.add_argument("--limit", type=int, default=20000)
    return p

def main(argv=None):
    args = argparser().parse_args(argv)
    if not 1 <= args.workers <= 5 or args.boards < 1 or args.limit < 1:
        raise ValueError("Use 1–5 workers, at least one board, and a positive action limit")
    catalog = json.loads((args.repo / "bots.json").read_text())
    names = {entry["id"]: entry["name"] for entry in catalog if entry.get("available", True)}
    bots = args.bots or list(names)
    if len(set(bots)) != len(bots) or set(bots) - set(names):
        raise ValueError("Duplicate or unavailable bots in selection")
    revision = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    board_seeds = list(range(args.seed, args.seed + args.boards))
    identity = {"revision": revision, "seed": args.seed,
                "opponents": [PLANNING]*3, "seatRotations": ROTATIONS}
    if args.cache.exists():
        cache = json.loads(args.cache.read_text())
        if cache["identity"] != identity:
            raise ValueError("Cache is from a different benchmark")
    else:
        cache = {"identity": identity, "winsByBoard": {}}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.repo.resolve(),)) as pool:
        futures = []
        for bot in bots:
            known = cache["winsByBoard"].get(bot, {})
            missing = [board for board in board_seeds if str(board) not in known]
            if missing:
                futures.append(pool.submit(evaluate_bot, bot, missing, args.limit))
        for complete, future in enumerate(as_completed(futures), start=1):
            bot, scores, wall = future.result()
            known = cache["winsByBoard"].setdefault(bot, {})
            known.update({str(board): wins for board, wins in scores})
            json_write(args.cache, cache)
            print(f"[{complete}/{len(futures)}] {bot}: added {len(scores)*4} games in {wall:.2f}s", flush=True)

    counts = {bot: [cache["winsByBoard"][bot][str(b)] for b in board_seeds] for bot in bots}
    order = sorted(bots, key=lambda bot: (-sum(counts[bot]), names[bot].casefold(), bot))
    previous, rank = None, None
    games = args.boards * ROTATIONS
    models = {}
    for display_order, bot in enumerate(order, start=1):
        samples = [wins/ROTATIONS for wins in counts[bot]]
        wins = sum(counts[bot])
        if wins != previous:
            previous, rank = wins, display_order
        row = {"rank": rank, "wins": wins, "games": games, "winRate": wins / games, "order": display_order}
        # Paired seat rotations are not independent trials. Use board-level
        # variation for the approximate interval, omit degenerate intervals.
        deviation = stdev(samples) if args.boards >= 12 else 0
        if deviation:
            margin = 1.96 * deviation / sqrt(args.boards)
            row["ci95"] = [max(0,mean(samples)-margin), min(1,mean(samples)+margin)]
        models[bot] = row
    panel = dict(identity, boards=args.boards, reference=0.25,
                 intervalMethod="Approximate 95% normal interval across board-level win shares")
    json_write(args.output, {
        "version": 1, "panel": panel, "models": models,
        "scope": "full catalog" if not args.bots else "selected subset"
    })
    print(f"{len(bots)} bots × {games} games scored in {perf_counter()-started:.2f}s", flush=True)

if __name__ == "__main__":
    main()
