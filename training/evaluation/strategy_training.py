"""Collect paired game outcomes and train a graph main-turn reranker."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from batched_ppo import continue_batch
from benchmark_ppo import MODELS, initialize, save_report
from ppo_policy import action_groups
from road_rollouts import ACTION_LIMIT, fork_simulation
from run import Simulation
from simulator import SEATS
from strategy_policy import OUTCOMES, ActionReranker, PlanFollower, plan_candidates
from tournament import tournament_bots
from train_ppo import load_checkpoint, save_checkpoint
from weighted_bot import PLANNING_WEIGHTS, WeightedBot


def sample_position(model, seed):
    seat = seed % len(SEATS)
    bot_seed = seed*len(SEATS) + seat
    graph = PlanFollower(model, bot_seed, seat)
    source = "planning" if seed//4 % 2 else "graph"
    planner = WeightedBot(bot_seed, seat, PLANNING_WEIGHTS)
    planner.tracker = graph.tracker
    simulation = Simulation(seed, tournament_bots(seed, seat, graph), resource_observers=True)
    rng = Random(f"strategy position {seed}")
    stage = ("early", "middle", "late")[seed//8 % 3]
    trade_response = seed//24 % 5 == 4
    eligible = 0
    snapshot = None
    for _ in range(ACTION_LIMIT):
        bot, view = simulation.decision()
        if bot is graph:
            high_score = max(view.scores)
            phase = "early" if high_score <= 4 else "middle" if high_score <= 7 else "late"
            if view.phase == "main" and phase == stage and bool(view.offer) == trade_response:
                groups, _ = action_groups(view, graph.last_offer, graph.last_counter)
                choices = sum(map(len, groups.values()))
                if choices >= (2 if trade_response else 4):
                    eligible += 1
                    if rng.randrange(eligible) == 0:
                        snapshot = deepcopy(simulation, {id(model): model})
            if source == "planning":
                planner.last_offer = graph.last_offer
                action = planner.choose(view)
                graph.remember(action, view.turn)
            else:
                action = graph.choose(view)
        else:
            action = bot.choose(view)
        simulation.advance(action)
        if simulation.game.winner is not None:
            return snapshot, {"source": source, "stage": stage, "trade_response": trade_response,
                              "eligible_positions": eligible}
    raise RuntimeError(f"Unfinished source game on board {seed}")


def outcome(simulation, seat, prefix_events, start_turn, plan_until):
    game = simulation.game
    if game.winner is None:
        raise RuntimeError("A plan continuation did not finish")
    scoring_build = False
    turn = start_turn
    for event in game.events[prefix_events:]:
        if event.kind == "turn":
            turn += 1
        if turn >= plan_until:
            break
        if event.kind == "build" and event.data[0] == seat and event.data[1] in ("city", "settlement"):
            scoring_build = True
    return [int(game.winner == seat), int(scoring_build), int(game.road_award == seat), int(game.army_award == seat)]


@torch.inference_mode()
def evaluate_position(seed, *, continuations, batch_size):
    model = MODELS["graph"]
    snapshot, context = sample_position(model, seed)
    if snapshot is None:
        return None
    graph, view = snapshot.decision()
    prepared = graph.prepare(view)
    before_offer, before_counter = graph.last_offer, graph.last_counter
    original = graph.choose(view)
    graph.last_offer, graph.last_counter = before_offer, before_counter
    embedding, nodes = model.encode(prepared.state)
    plans, features = plan_candidates(graph, view, prepared, embedding, nodes, original)
    seat = view.seat
    first_own_turn = view.turn + (seat - snapshot.game.active) % len(SEATS)
    plan_until = first_own_turn + 2*len(SEATS)
    prefix_events = len(snapshot.game.events)
    results = [[None]*continuations for _ in plans]

    def pending():
        for repeat in range(continuations):
            for index, plan in enumerate(plans):
                simulation = fork_simulation(snapshot, model, plan.action, f"strategy future {seed} {repeat}")
                if simulation.game.winner is not None:
                    results[index][repeat] = outcome(simulation, seat, prefix_events, view.turn, plan_until)
                    continue
                follower = simulation.bots[seat]
                follower.goal = plan.goal
                follower.plan_until = plan_until
                yield (index, repeat), simulation

    for (index, repeat), simulation in continue_batch(pending(), batch_size, limit=ACTION_LIMIT):
        if simulation.game.winner is None:
            raise RuntimeError(f"Unfinished continuation on board {seed}, plan {index}, repeat {repeat}")
        results[index][repeat] = outcome(simulation, seat, prefix_events, view.turn, plan_until)
    return {**context, "seat": seat, "turn": view.turn,
            "plans": [{"action": [plan.action.kind, plan.action.args], "goal": plan.goal,
                       "wins_now": plan.wins_now} for plan in plans],
            "features": [[round(value, 6) for value in row] for row in features.tolist()], "outcomes": results}


def collect(args):
    model = load_checkpoint(args.base)
    if not model.graph or getattr(model, "action_reranker", None) is not None:
        raise ValueError("Collection needs a frozen graph checkpoint")
    configuration = {"seed": args.seed, "positions": args.positions, "continuations": args.continuations,
                     "batch_size": args.batch_size, "lineup": "tournament", "outcomes": list(OUTCOMES),
                     "base_sha256": sha256(args.base.read_bytes()).hexdigest()}
    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    report = {"configuration": configuration, "boards": {}}
    if args.dataset.exists():
        report = json.loads(args.dataset.read_text(encoding="utf-8"))
        if report["configuration"] != configuration:
            raise ValueError("Existing dataset has a different configuration")
    boards = report["boards"]
    collected = sum(row is not None for row in boards.values())
    evaluate = partial(evaluate_position, continuations=args.continuations, batch_size=args.batch_size)
    start, stop = args.seed + len(boards), args.seed + args.max_boards
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=({"graph": args.base},)) as pool:
        while start < stop and collected < args.positions:
            count = min(args.workers*3, stop-start, args.positions-collected)
            seeds = range(start, start+count)
            for seed, row in zip(seeds, pool.map(evaluate, seeds)):
                boards[str(seed)] = row
                collected += row is not None
            start += count
            save_report(args.dataset, report)
            print(f"Collected {collected}/{args.positions} positions from {len(boards)} boards", flush=True)
    if collected != args.positions:
        raise RuntimeError(f"Collected {collected} positions. Increase --max-boards to continue.")


def tensor_batch(rows):
    features = pad_sequence([torch.tensor(row["features"]) for row in rows], batch_first=True)
    outcomes = pad_sequence([torch.tensor(row["outcomes"], dtype=torch.float32) for row in rows], batch_first=True)
    counts = torch.tensor([len(row["plans"]) for row in rows])
    mask = torch.arange(features.shape[1])[None, :] < counts[:, None]
    winning = pad_sequence([torch.tensor([plan["wins_now"] for plan in row["plans"]]) for row in rows],
                           batch_first=True)
    return features, outcomes, mask, winning


def training_loss(logits, outcomes, mask):
    targets = outcomes.mean(dim=2)
    loss = nn.functional.binary_cross_entropy_with_logits(logits[mask], targets[mask], reduction="none")
    wins = outcomes[..., 0]
    differences = wins[:, :, None] - wins[:, None, :]
    discordant = (differences != 0).sum(dim=-1)
    left_wins = (differences > 0).sum(dim=-1)
    logit_difference = logits[..., 0][:, :, None] - logits[..., 0][:, None, :]
    ranking = nn.functional.binary_cross_entropy_with_logits(
        logit_difference, left_wins/discordant.clamp_min(1), reduction="none")
    weight = discordant * (mask[:, :, None] & mask[:, None, :]).triu(1)
    return loss[:, 0].mean() + 0.15*loss[:, 1:].mean() + 0.25*(ranking*weight).sum()/weight.sum().clamp_min(1)


@torch.no_grad()
def validate(reranker, features, outcomes, mask, winning):
    logits = reranker(features)[..., 0]
    wins = outcomes[..., 0].mean(dim=-1)
    win_loss = nn.functional.binary_cross_entropy_with_logits(logits[mask], wins[mask]).item()
    best = logits.masked_fill(~mask, -torch.inf).masked_fill(winning, torch.inf).argmax(dim=-1)
    selected = wins.gather(1, best[:, None]).squeeze(1)
    return {"win_loss": win_loss, "selected_rollout_win_rate": selected.mean().item(),
            "original_rollout_win_rate": wins[:, 0].mean().item()}


def train(args):
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    initial_sha = sha256(args.base.read_bytes()).hexdigest()
    if initial_sha != data["configuration"]["base_sha256"]:
        raise ValueError("The dataset was generated from a different base checkpoint")
    boards = {seed: row for seed, row in data["boards"].items() if row is not None}
    if len(boards) != data["configuration"]["positions"] or len(boards) < 5:
        raise ValueError("Training requires at least five positions from a completed dataset")
    torch.manual_seed(args.seed)
    model = load_checkpoint(args.base)
    order = sorted(boards, key=int)
    Random(args.seed).shuffle(order)
    split = max(1, len(order)//5)
    validation, training = order[:split], order[split:]
    train_features, train_targets, train_mask, _ = tensor_batch([boards[seed] for seed in training])
    valid = tensor_batch([boards[seed] for seed in validation])
    reranker = ActionReranker(train_features.shape[-1])
    reranker.mean.copy_(train_features[train_mask].mean(dim=0))
    reranker.scale.copy_(train_features[train_mask].std(dim=0).clamp_min(0.05))
    optimizer = torch.optim.AdamW(reranker.parameters(), lr=1e-3, weight_decay=1e-2)
    best_loss, best_weights, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, args.epochs+1):
        for indices in torch.randperm(len(training)).split(32):
            logits = reranker(train_features[indices])
            loss = training_loss(logits, train_targets[indices], train_mask[indices])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(reranker.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = validate(reranker, *valid)
        history.append({"epoch": epoch, **metrics})
        if metrics["win_loss"] < best_loss:
            best_loss = metrics["win_loss"]
            best_weights = deepcopy(reranker.state_dict())
            best_epoch = epoch
    reranker.load_state_dict(best_weights)
    model.action_reranker = reranker.eval()
    save_checkpoint(model, args.checkpoint)
    report = {"base_sha256": initial_sha, "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
              "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(), "training_seed": args.seed,
              "training_boards": training, "validation_boards": validation, "selected_epoch": best_epoch,
              "validation": history[best_epoch-1], "history": history}
    save_report(args.checkpoint.with_suffix(".json"), report)
    print(f"Selected epoch {best_epoch}/{args.epochs} on {len(validation)} validation boards", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_args = commands.add_parser("collect")
    train_args = commands.add_parser("train")
    for command in (collect_args, train_args):
        command.add_argument("--base", type=Path, default=Path("checkpoints/graph-imitation.pt"))
        command.add_argument("--dataset", type=Path, default=Path("checkpoints/strategy-rollouts.json"))
    collect_args.add_argument("--seed", type=int, default=1840000)
    collect_args.add_argument("--positions", type=int, default=500)
    collect_args.add_argument("--continuations", type=int, default=8)
    collect_args.add_argument("--max-boards", type=int, default=5000)
    collect_args.add_argument("--workers", type=int, default=6)
    collect_args.add_argument("--batch-size", type=int, default=24)
    train_args.add_argument("--seed", type=int, default=1849000)
    train_args.add_argument("--epochs", type=int, default=20)
    train_args.add_argument("--checkpoint", type=Path, default=Path("checkpoints/graph-strategy.pt"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.command == "collect" and (min(args.positions, args.continuations, args.workers, args.batch_size) < 1
                                      or args.max_boards < args.positions):
        parser.error("Use positive counts and at least as many boards as positions")
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        if args.checkpoint.exists() or args.checkpoint.with_suffix(".json").exists():
            parser.error("Choose a new checkpoint and report path")
    torch.set_num_threads(1)
    {"collect": collect, "train": train}[args.command](args)


if __name__ == "__main__":
    main()
