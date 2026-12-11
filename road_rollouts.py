"""Compare two road decisions from each sampled Catan position."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch

from batched_ppo import continue_batch
from benchmark_ppo import MODELS, initialize, paired_difference, save_report, tournament_candidate
from ppo_policy import PpoBot
from ppo_road import opens_settlement_site, projected_length, road_lengths
from run import Simulation
from simulator import Game, SEATS
from tournament import tournament_bots
from weighted_bot import PLANNING_WEIGHTS, WeightedBot

ACTION_LIMIT = 20000


def road_context(view, action, planner):
    edge, = action.args
    lengths = list(road_lengths(view.buildings, view.roads))
    previous = lengths[view.seat]
    lengths[view.seat] = projected_length(view.buildings, view.roads, view.seat, edge)
    award = Game.award(lengths, 5, view.road_award)
    return {
        "planning_road_score": planner.score(view, action),
        "longest_road_gain": lengths[view.seat] - previous,
        "claims_longest_road": award == view.seat and view.road_award != view.seat,
        "already_holds_longest_road": view.road_award == view.seat,
        "opens_settlement_site": opens_settlement_site(view, edge),
    }


def sample_position(model, seed):
    """Choose one disagreement uniformly from the graph's main-turn roads on a board."""
    seat = seed % len(SEATS)
    graph = tournament_candidate(model, seed, seat)
    planner = WeightedBot(seed*len(SEATS) + seat, seat, PLANNING_WEIGHTS)
    planner.tracker = graph.tracker
    simulation = Simulation(seed, tournament_bots(seed, seat, graph), resource_observers=True)
    rng = Random(f"road position {seed}")
    selected = None
    eligible = 0
    for _ in range(ACTION_LIMIT):
        bot, view = simulation.decision()
        action = bot.choose(view)
        if bot is graph and view.phase == "main" and view.offer is None and action.kind == "road":
            planner.last_offer = graph.last_offer
            alternative = planner.choose(view)
            if alternative != action:
                eligible += 1
                if rng.randrange(eligible) == 0:
                    selected = (deepcopy(simulation, {id(model): model}), action, alternative,
                                road_context(view, action, planner))
        simulation.advance(action)
        if simulation.game.winner is not None:
            return selected, eligible
    raise RuntimeError(f"Unfinished source game on board {seed}")


def fork_simulation(snapshot, model, action, seed):
    """Keep dealt cards and policy memory, with paired randomness for future moves."""
    simulation = deepcopy(snapshot, {id(model): model})
    rng = Random(seed)
    simulation.game.rng.seed(rng.getrandbits(64))
    Random(rng.getrandbits(64)).shuffle(simulation.game.deck)
    for bot in simulation.bots:
        bot_seed = rng.getrandbits(63)
        if isinstance(bot, PpoBot):
            bot.rng.manual_seed(bot_seed)
        else:
            bot.rng.seed(bot_seed)
    bot, view = simulation.decision()
    bot.remember(action, view.turn)
    simulation.advance(action)
    return simulation


@torch.inference_mode()
def evaluate_board(seed, *, continuations, batch_size):
    model = MODELS["graph"]
    selected, eligible = sample_position(model, seed)
    if selected is None:
        return None
    snapshot, graph_action, planning_action, context = selected
    seat = snapshot.game.actor
    actions = {"graph": graph_action, "planning": planning_action}
    wins = {name: [False]*continuations for name in actions}
    awards = {name: [False]*continuations for name in actions}
    pending = []
    for replicate in range(continuations):
        for name, action in actions.items():
            simulation = fork_simulation(snapshot, model, action, f"road continuation {seed} {replicate}")
            if simulation.game.winner is None:
                pending.append(((name, replicate), simulation))
            else:
                wins[name][replicate] = simulation.game.winner == seat
                awards[name][replicate] = simulation.game.road_award == seat
    for (name, replicate), simulation in continue_batch(pending, batch_size, limit=ACTION_LIMIT):
        if simulation.game.winner is None:
            raise RuntimeError(f"Unfinished {name} continuation {replicate} from board {seed}")
        wins[name][replicate] = simulation.game.winner == seat
        awards[name][replicate] = simulation.game.road_award == seat
    return {"seat": seat, "turn": snapshot.game.turn, "eligible_positions": eligible,
            "actions_before_fork": len(snapshot.actions),
            "moves": {name: [action.kind, action.args] for name, action in actions.items()},
            "road": context, "wins": wins, "longest_road_at_finish": awards}


def summarize_positions(positions, continuations):
    graph = {seed: [sum(row["wins"]["graph"]), continuations, 0] for seed, row in positions.items()}
    planning = {seed: [sum(row["wins"]["planning"]), continuations, 0] for seed, row in positions.items()}
    summary = {"positions": len(positions), "pairs": len(positions)*continuations,
               "graph_wins": sum(row[0] for row in graph.values()),
               "planning_wins": sum(row[0] for row in planning.values()),
               "graph_longest_road_at_finish": sum(sum(row["longest_road_at_finish"]["graph"])
                                                  for row in positions.values()),
               "planning_longest_road_at_finish": sum(sum(row["longest_road_at_finish"]["planning"])
                                                     for row in positions.values())}
    if len(positions) >= 2:
        summary.update(paired_difference(graph, planning, continuations))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=1830000)
    parser.add_argument("--positions", type=int, default=100)
    parser.add_argument("--continuations", type=int, default=8)
    parser.add_argument("--max-boards", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/road-rollouts.json"))
    args = parser.parse_args()
    if args.seed < 0 or min(args.positions, args.continuations, args.workers, args.batch_size) < 1:
        parser.error("Use a nonnegative seed and positive positions, continuations, workers, and batch size")
    if args.max_boards < args.positions:
        parser.error("--max-boards must be at least --positions")

    config = {"seed": args.seed, "positions": args.positions, "continuations": args.continuations,
              "batch_size": args.batch_size, "lineup": "tournament",
              "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest()}
    if args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if report["configuration"] != config:
            parser.error("Existing report has a different configuration")
    else:
        report = {"configuration": config, "boards": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    boards = report["boards"]
    positions = {seed: row for seed, row in boards.items() if row is not None}
    evaluate = partial(evaluate_board, continuations=args.continuations, batch_size=args.batch_size)
    batch = args.workers*3
    start, stop = args.seed + len(boards), args.seed + args.max_boards
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=({"graph": args.checkpoint},)) as pool:
        while start < stop and len(positions) < args.positions:
            count = min(batch, stop - start, args.positions - len(positions))
            seeds = range(start, start + count)
            for seed, row in zip(seeds, pool.map(evaluate, seeds)):
                boards[str(seed)] = row
                if row is not None:
                    positions[str(seed)] = row
                save_report(args.output, report)
                if row is not None and (len(positions) % 10 == 0 or len(positions) == args.positions):
                    print(f"Collected {len(positions)}/{args.positions} positions from {len(boards)} boards", flush=True)
            start += count
    if len(positions) < args.positions:
        raise RuntimeError(f"Collected {len(positions)} positions. Increase --max-boards to continue.")

    placement = {seed: row for seed, row in positions.items() if row["moves"]["planning"][0] == "road"}
    timing = {seed: row for seed, row in positions.items() if seed not in placement}
    groups = {"all": positions, "placement": placement, "timing": timing}
    for name in ("claims_longest_road", "opens_settlement_site"):
        groups[name] = {seed: row for seed, row in positions.items() if row["road"][name]}
    groups["extends_without_claiming"] = {seed: row for seed, row in positions.items()
                                         if row["road"]["longest_road_gain"] > 0
                                         and not row["road"]["claims_longest_road"]}
    groups["planning_scores_road_nonpositive"] = {seed: row for seed, row in positions.items()
                                                  if row["road"]["planning_road_score"] <= 0}
    report["summary"] = {name: summarize_positions(group, args.continuations) for name, group in groups.items()}
    save_report(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
