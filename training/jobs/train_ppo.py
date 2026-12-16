"""Imitate, train, and evaluate the four-player action-masked PPO policy."""
import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import replace
from itertools import combinations, count
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ppo_graph import action_nodes
from ppo_policy import (KIND_INDEX, ActorCritic, Decision, PpoBot, action_details,
                        action_groups, state_features)
from ppo_road import RoadFeatures
from ppo_trade import TradeFeatures
from run import simulate
from simulator import SEATS
from weighted_bot import PLANNING_WEIGHTS, WeightedBot

ROAD_WEIGHTS = replace(PLANNING_WEIGHTS, road_race=1)
CHECKPOINT_VERSION = 1
PPO_RATIO_BOUNDS = (0.8, 1.2)


def episode_advantages(samples, won, gamma=0.995, trace=0.97):
    """Compute GAE with a terminal win reward and no cross-game bootstrap."""
    advantages = []
    next_value = 0.0
    advantage = 0.0
    reward = float(won)
    for sample in reversed(samples):
        delta = reward + gamma*next_value - sample.value
        advantage = delta + gamma*trace*advantage
        advantages.append(advantage)
        next_value = sample.value
        reward = 0.0
    return list(reversed(advantages))


def training_bots(agent, learner, archive, seed, opponent_rng, *, self_play=False, opponent="mixed"):
    planning = ("planning", PLANNING_WEIGHTS)
    road = ("road", ROAD_WEIGHTS)
    opponents = [planning, planning, planning]
    archived_seat = None
    snapshot_game = False
    if opponent == "mixed":
        opponents[1] = road
        rotation = (seed // len(SEATS)) % len(opponents)
        opponents = opponents[rotation:] + opponents[:rotation]
        archived_seat = (learner + 1 + rotation) % len(SEATS)
        snapshot_game = self_play and seed % 3 == 0

    bots, lineup = [], []
    for seat in SEATS:
        if seat == learner:
            bots.append(agent)
            continue
        label, weights = opponents.pop(0)
        bot_seed = seed*len(SEATS) + seat
        if archive and (snapshot_game or seat == archived_seat):
            bots.append(PpoBot(opponent_rng.choice(archive), bot_seed, seat))
            lineup.append("snapshot")
        else:
            bots.append(WeightedBot(bot_seed, seat, weights))
            lineup.append(label)
    return bots, " + ".join(sorted(lineup))


def rollout(model, archive, seeds, minimum_actions, *, opponent_rng, self_play=False, opponent="mixed"):
    samples, advantages = [], []
    games, wins = Counter(), Counter()
    offers = trades = 0
    while len(samples) < minimum_actions:
        seed = next(seeds)
        learner = seed % len(SEATS)
        agent = PpoBot(model, seed*len(SEATS) + learner, learner, record=True)
        bots, lineup = training_bots(agent, learner, archive, seed, opponent_rng,
                                     self_play=self_play, opponent=opponent)
        game, _ = simulate(seed, bots=bots, resource_observers=True)
        if game.winner is None:
            raise RuntimeError(f"Unfinished training game on seed {seed}")
        won = game.winner == learner
        games[lineup] += 1
        wins[lineup] += won
        for event in game.events:
            if event.kind in ("offer", "counter") and event.data[0].maker == learner:
                offers += 1
            if event.kind == "trade":
                offer = event.data[0]
                trades += learner in (offer.maker, offer.target)
        samples.extend(agent.samples)
        advantages.extend(episode_advantages(agent.samples, won))
    return samples, torch.tensor(advantages), (games, wins, offers, trades)


def batch_distributions(model, batch):
    states = torch.stack([sample.state for sample in batch])
    masks = torch.stack([sample.mask for sample in batch])
    kinds = torch.tensor([sample.kind for sample in batch])
    choices = torch.tensor([sample.choice for sample in batch])
    details = pad_sequence([sample.details for sample in batch], batch_first=True)
    lengths = torch.tensor([len(sample.details) for sample in batch])
    detail_masks = torch.arange(details.shape[1])[None, :] < lengths[:, None]

    embedding, nodes = model.encode(states)
    node_indices = pad_sequence([sample.node_indices for sample in batch],
                                batch_first=True) if model.graph else None
    type_dist = model.type_distribution(embedding, masks)
    detail_dist = model.detail_distribution(embedding, kinds, details, detail_masks,
                                            nodes=nodes, node_indices=node_indices)
    return embedding, type_dist, detail_dist, kinds, choices


def ppo_update(model, optimizer, samples, advantages, epochs=4, batch_size=128):
    old_values = torch.tensor([sample.value for sample in samples])
    returns = advantages + old_values
    scaled = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    losses = []
    for _ in range(epochs):
        for indices in torch.randperm(len(samples)).split(batch_size):
            batch = [samples[i] for i in indices.tolist()]
            previous = torch.tensor([sample.log_prob for sample in batch])
            embedding, type_dist, detail_dist, kinds, choices = batch_distributions(model, batch)
            log_probs = type_dist.log_prob(kinds) + detail_dist.log_prob(choices)
            ratios = (log_probs - previous).exp()
            policy_loss = -torch.minimum(ratios*scaled[indices],
                                         ratios.clamp(*PPO_RATIO_BOUNDS)*scaled[indices]).mean()
            value_loss = nn.functional.mse_loss(model.value(embedding).squeeze(-1), returns[indices])
            entropy = (type_dist.entropy() + detail_dist.entropy()).mean()
            loss = policy_loss + 0.5*value_loss - 0.01*entropy
            if not torch.isfinite(loss):
                raise RuntimeError("PPO produced a nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
    return sum(losses)/len(losses)


@torch.no_grad()
def policy_change(model, samples, batch_size=128):
    """Compare the updated policy with the rollout on decisions that had a choice."""
    choices = [sample for sample in samples if len(sample.details) > 1 or sample.mask.sum() > 1]
    low, high = PPO_RATIO_BOUNDS
    kl = clipped = 0
    for start in range(0, len(choices), batch_size):
        batch = choices[start:start+batch_size]
        previous = torch.tensor([sample.log_prob for sample in batch])
        _, kinds, details, kind, choice = batch_distributions(model, batch)
        log_ratio = kinds.log_prob(kind) + details.log_prob(choice) - previous
        ratios = log_ratio.exp()
        kl += (log_ratio.expm1() - log_ratio).sum().item()
        clipped += ((ratios < low) | (ratios > high)).sum().item()
    return len(choices), kl/max(1, len(choices)), clipped/max(1, len(choices))


class Demonstrator(WeightedBot):
    def __init__(self, seed, seat, *, trade_features=False, road_features=False, opening_features=False,
                 belief_features=False, graph=False):
        super().__init__(seed, seat, ROAD_WEIGHTS)
        self.trade_features = trade_features
        self.road_features = road_features
        self.opening_features = opening_features
        self.belief_features = belief_features
        self.graph = graph
        self.decisions = []

    def choose(self, view):
        previous_offer = self.last_offer
        action = super().choose(view)
        groups, mask = action_groups(view, previous_offer, -1)
        kind = KIND_INDEX[action.kind]
        options = groups.get(kind, ())
        if action not in options:
            raise ValueError(f"Teacher action is outside the policy action space: {action}")
        trade = TradeFeatures(view, self.tracker, groups) if self.trade_features else None
        road = RoadFeatures(view, groups) if self.road_features else None
        state = state_features(view, self.tracker, trade, road, belief_features=self.belief_features,
                               graph=self.graph)
        self.decisions.append(Decision(state, mask, kind,
                                       action_details(view, options, self.tracker, trade, road,
                                                      opening_features=self.opening_features,
                                                      belief_features=self.belief_features),
                                       options.index(action),
                                       node_indices=action_nodes(options) if self.graph else None))
        return action


def demonstrations(seeds, *, trade_features=False, road_features=False, opening_features=False,
                   belief_features=False, graph=False):
    decisions, targets = [], []
    for n, seed in enumerate(seeds, start=1):
        teachers = [(seed + offset) % len(SEATS) for offset in (0, 1)]
        bots = [Demonstrator(seed*4+seat, seat, trade_features=trade_features,
                             road_features=road_features,
                             opening_features=opening_features,
                             belief_features=belief_features, graph=graph) if seat in teachers
                else WeightedBot(seed*4+seat, seat, PLANNING_WEIGHTS) for seat in SEATS]
        game, _ = simulate(seed, bots=bots)
        if game.winner is None:
            raise RuntimeError(f"Unfinished demonstration game on seed {seed}")
        for seat in teachers:
            moves = bots[seat].decisions
            decisions.extend(moves)
            targets.extend(float(game.winner == seat)*0.995**remaining
                           for remaining in reversed(range(len(moves))))
        if n % 32 == 0 or n == len(seeds):
            print(f"Expert games {n}/{len(seeds)}: {len(decisions)} decisions", flush=True)
    return decisions, torch.tensor(targets)


def imitate(args):
    torch.manual_seed(args.seed)
    model = ActorCritic(trade_features=args.trade_features, road_features=args.road_features,
                        opening_features=args.opening_features, belief_features=args.belief_features,
                        graph=args.graph)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    samples, returns = demonstrations(range(args.seed, args.seed+args.games),
                                      trade_features=args.trade_features,
                                      road_features=args.road_features,
                                      opening_features=args.opening_features,
                                      belief_features=args.belief_features, graph=args.graph)
    for epoch in range(args.epochs):
        nll = 0.0
        for indices in torch.randperm(len(samples)).split(128):
            batch = [samples[i] for i in indices.tolist()]
            embedding, type_dist, detail_dist, kinds, choices = batch_distributions(model, batch)
            imitation_loss = -(type_dist.log_prob(kinds) + detail_dist.log_prob(choices)).mean()
            value_loss = nn.functional.mse_loss(model.value(embedding).squeeze(-1), returns[indices])
            loss = imitation_loss + 0.25*value_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Imitation produced a nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            nll += imitation_loss.item()*len(batch)
        print(f"Imitation epoch {epoch+1}: action loss {nll/len(samples):.4f}", flush=True)
    save_checkpoint(model, args.checkpoint)


def save_checkpoint(model, checkpoint):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": CHECKPOINT_VERSION, "model": model.state_dict(),
               "trade_features": model.trade_features, "road_features": model.road_features,
               "opening_features": model.opening_features, "belief_features": model.belief_features,
               "graph": model.graph}
    reranker = getattr(model, "action_reranker", None)
    if reranker is not None:
        payload["action_reranker_inputs"] = reranker.inputs
    with checkpoint.open("xb") as output:
        torch.save(payload, output)
    print(f"Saved {checkpoint}", flush=True)


def load_checkpoint(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["version"] != CHECKPOINT_VERSION:
        raise ValueError("Unsupported PPO checkpoint version")
    model = ActorCritic(trade_features=state.get("trade_features", False),
                        road_features=state.get("road_features", False),
                        opening_features=state.get("opening_features", False),
                        belief_features=state.get("belief_features", False),
                        graph=state.get("graph", False))
    if "action_reranker_inputs" in state:
        from strategy_policy import ActionReranker
        model.action_reranker = ActionReranker(state["action_reranker_inputs"])
    model.load_state_dict(state["model"])
    return model


def init_graph(args):
    torch.manual_seed(args.seed)
    model = ActorCritic(graph=True, trade_features=True, road_features=True, opening_features=True)
    save_checkpoint(model, args.checkpoint)


def train(args):
    path = args.checkpoint
    intermediate = {update: path.with_name(f"{path.stem}-update-{update:02d}{path.suffix}")
                    for update in range(1, args.updates)} if args.save_intermediate else {}
    for checkpoint in intermediate.values():
        if checkpoint.exists():
            raise FileExistsError(f"Intermediate checkpoint already exists: {checkpoint}")
    torch.manual_seed(args.seed)
    model = load_checkpoint(args.initialize_from) if args.initialize_from else ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    mixed = args.training_opponent == "mixed"
    warm_start = args.initialize_from is not None and mixed
    archive = deque((deepcopy(model).eval(),) if warm_start else (), maxlen=4)
    seeds = count(args.seed)
    opponent_rng = Random(f"training opponents {args.seed}")
    for update in range(1, args.updates + 1):
        samples, advantages, (games, wins, offers, trades) = rollout(
            model, archive, seeds, args.batch_actions, opponent_rng=opponent_rng, self_play=warm_start,
            opponent=args.training_opponent)
        loss = ppo_update(model, optimizer, samples, advantages)
        choices, kl, clip_fraction = policy_change(model, samples)
        if mixed:
            archive.append(deepcopy(model).eval())
        print(f"Update {update}: {len(samples)} decisions ({choices} with a choice), "
              f"{sum(games.values())} completed games, {sum(wins.values())} wins, "
              f"{offers} learner offers/counters, {trades} learner trades, "
              f"approximate KL {kl:.5f}, clip fraction {clip_fraction:.1%}, "
              f"loss {loss:.4f}", flush=True)
        for lineup in sorted(games):
            print(f"  {lineup}: {wins[lineup]}/{games[lineup]} wins", flush=True)
        if update in intermediate:
            save_checkpoint(model, intermediate[update])
    save_checkpoint(model, args.checkpoint)


def evaluation_bot(model, seed, seat):
    if getattr(model, "action_reranker", None) is not None:
        from strategy_policy import StrategicBot
        return StrategicBot(model, seed, seat)
    return PpoBot(model, seed, seat)


def evaluation_bots(model, weights, reference, seed, candidate_seats):
    bots = []
    for seat in SEATS:
        bot_seed = seed*4+seat
        if seat in candidate_seats:
            bot = evaluation_bot(model, bot_seed, seat)
        elif reference is not None:
            bot = evaluation_bot(reference, bot_seed, seat)
        else:
            bot = WeightedBot(bot_seed, seat, weights)
        bots.append(bot)
    return bots


def evaluation_result(game, candidate_seats):
    if game.winner is None:
        return 0, 0, 0
    trades = sum(event.kind == "trade" and
                 (event.data[0].maker in candidate_seats or event.data[0].target in candidate_seats)
                 for event in game.events)
    return int(game.winner in candidate_seats), 1, trades


def evaluate_seed(model, weights, reference, seed, candidate_count=2):
    wins = completed = trades = 0
    for candidate_seats in combinations(SEATS, candidate_count):
        bots = evaluation_bots(model, weights, reference, seed, candidate_seats)
        game, _ = simulate(seed, bots=bots, resource_observers=True)
        won, finished, exchanges = evaluation_result(game, candidate_seats)
        wins += won
        completed += finished
        trades += exchanges
    return wins, completed, trades


def evaluate(args):
    model = load_checkpoint(args.checkpoint).eval()
    weights = ROAD_WEIGHTS if args.opponent == "road" else PLANNING_WEIGHTS
    reference = load_checkpoint(args.reference_checkpoint).eval() if args.reference_checkpoint else None
    label = args.reference_checkpoint.name if reference is not None else (args.opponent or "planning")
    wins = trades = games = 0
    for seed in range(args.seed, args.seed + args.seeds):
        seed_wins, completed, seed_trades = evaluate_seed(model, weights, reference, seed)
        if completed != 6:
            raise RuntimeError(f"Unfinished evaluation game on seed {seed}")
        wins += seed_wins
        trades += seed_trades
        games += completed
    print(f"Policy vs. {label}: {wins}/{games} wins ({wins/games:.1%}); "
          f"{trades} completed trades involving PPO")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    imitation = commands.add_parser("imitate")
    imitation.add_argument("--games", type=int, default=160)
    imitation.add_argument("--epochs", type=int, default=10)
    imitation.add_argument("--trade-features", action="store_true")
    imitation.add_argument("--road-features", action="store_true")
    imitation.add_argument("--opening-features", action="store_true")
    imitation.add_argument("--belief-features", action="store_true")
    imitation.add_argument("--graph", action="store_true", help="Use the graph policy")
    imitation.add_argument("--seed", type=int, default=300000)
    imitation.add_argument("--checkpoint", type=Path, default=Path("checkpoints/imitation.pt"))
    graph = commands.add_parser("init-graph", help="Save a randomly initialized graph policy")
    graph.add_argument("--seed", type=int, default=0)
    graph.add_argument("--checkpoint", type=Path, default=Path("checkpoints/graph-untrained.pt"))
    training = commands.add_parser("train")
    training.add_argument("--updates", type=int, default=2)
    training.add_argument("--batch-actions", type=int, default=1024)
    training.add_argument("--seed", type=int, default=100000)
    training.add_argument("--initialize-from", type=Path)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--training-opponent", choices=("mixed", "planning"), default="mixed",
                          help="Use planning for one learner against three frozen planning bots")
    training.add_argument("--save-intermediate", action="store_true", help="Save each update's policy")
    training.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo.pt"))
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--seeds", type=int, default=2)
    evaluation.add_argument("--seed", type=int, default=200000)
    opponent = evaluation.add_mutually_exclusive_group()
    opponent.add_argument("--opponent", choices=("planning", "road"))
    opponent.add_argument("--reference-checkpoint", type=Path)
    evaluation.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ppo.pt"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.command in ("train", "imitate", "init-graph") and args.checkpoint.exists():
        parser.error("Checkpoint already exists. Choose a new --checkpoint path.")
    if args.command == "train" and min(args.updates, args.batch_actions, args.learning_rate) <= 0:
        parser.error("--updates, --batch-actions and --learning-rate must be positive")
    if args.command == "imitate" and min(args.games, args.epochs) < 1:
        parser.error("--games and --epochs must be positive")
    if args.command == "evaluate" and args.seeds < 1:
        parser.error("--seeds must be positive")

    torch.set_num_threads(1)
    {"imitate": imitate, "init-graph": init_graph, "train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
