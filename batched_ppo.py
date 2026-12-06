"""Batched inference for independent, seeded evaluation games."""
from collections import defaultdict
from itertools import islice

import torch

from ppo_policy import CERTAIN, PpoBot
from run import Simulation
from simulator import Action


def sample(probabilities, bot):
    return torch.multinomial(probabilities, 1, generator=bot.rng).item()


def sample_details(model, rows, embeddings, kinds):
    choices = [0]*len(rows)
    multiple = []
    for index, (bot, _, options, details) in enumerate(rows):
        if len(options) == 1:
            sample(CERTAIN, bot)
        else:
            multiple.append(index)
    if not multiple:
        return choices

    contexts = embeddings[multiple] + model.kind_embedding(kinds[multiple])
    details = [rows[index][3] for index in multiple]
    sizes = [len(row) for row in details]
    packed = torch.cat(details)
    contexts = contexts.repeat_interleave(torch.tensor(sizes), dim=0, output_size=len(packed))
    logits = model.score_details(contexts, packed)
    for index, row in zip(multiple, logits.split(sizes)):
        # Match Categorical's normalization on the original, unpadded choice set.
        probabilities = (row - row.logsumexp(dim=0)).softmax(dim=0)
        choices[index] = sample(probabilities, rows[index][0])
    return choices


@torch.inference_mode()
def choose_batch(decisions):
    """Choose one move per game, keeping each bot's own random stream."""
    actions = [None]*len(decisions)
    policies = defaultdict(list)
    for index, (bot, view) in enumerate(decisions):
        if isinstance(bot, PpoBot):
            prepared = bot.prepare(view)
            if isinstance(prepared, Action):
                actions[index] = prepared
            else:
                policies[bot.model].append((index, bot, view, prepared))
        else:
            actions[index] = bot.choose(view)

    for model, turns in policies.items():
        states = torch.stack([prepared.state for _, _, _, prepared in turns])
        masks = torch.stack([prepared.mask for _, _, _, prepared in turns])
        embeddings = model.encoder(states)
        probabilities = model.type_distribution(embeddings, masks).probs
        kinds = [sample(probs, bot) for probs, (_, bot, _, _) in zip(probabilities, turns)]
        rows = []
        for (_, bot, view, prepared), kind in zip(turns, kinds):
            options = prepared.groups[kind]
            details = None
            if len(options) > 1:
                options, details = bot.detail_inputs(view, prepared, kind)
            rows.append((bot, view, options, details))
        details = sample_details(model, rows, embeddings, torch.tensor(kinds))
        for (index, _, _, _), (bot, view, options, _), choice in zip(turns, rows, details):
            action = options[choice]
            bot.remember(action, view.turn)
            actions[index] = action
    return actions


def simulate_batch(matches, batch_size, *, limit=20000):
    """Yield finished runs with their identifiers, refilling seats as games finish."""
    pending = ((identifier, Simulation(seed, bots, resource_observers=True))
               for identifier, seed, bots in matches)
    active = list(islice(pending, batch_size))
    while active:
        actions = choose_batch([simulation.decision() for _, simulation in active])
        following = []
        for (identifier, simulation), action in zip(active, actions):
            simulation.advance(action)
            if simulation.game.winner is not None or len(simulation.actions) >= limit:
                yield identifier, simulation
                following.extend(islice(pending, 1))
            else:
                following.append((identifier, simulation))
        active = following
