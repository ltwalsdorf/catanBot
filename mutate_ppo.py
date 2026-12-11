"""Generate six seeded policy mutations from a PPO checkpoint."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch

from train_ppo import load_checkpoint, save_checkpoint


MUTATION_SCALES = (0.025, 0.025, 0.05, 0.05, 0.10, 0.10)


def policy_noise(model, seed):
    generator = torch.Generator().manual_seed(seed)
    for name, parameter in model.named_parameters():
        if name.startswith("value."):
            continue
        rms = parameter.square().mean().sqrt().item()
        noise = torch.randn(parameter.shape, dtype=parameter.dtype, generator=generator)
        yield name, noise, rms


@torch.no_grad()
def mutate_policy(parent, scale, seed):
    model = deepcopy(parent)
    parameters = dict(model.named_parameters())
    for name, noise, rms in policy_noise(parent, seed):
        parameters[name].add_(noise, alpha=scale * rms)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--seed", type=int, default=1499000, help="Seed for the first mutation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    parent = load_checkpoint(args.parent)
    args.output_directory.mkdir(parents=True)
    for index, scale in enumerate(MUTATION_SCALES, start=1):
        model = mutate_policy(parent, scale, args.seed + index - 1)
        save_checkpoint(model, args.output_directory / f"mutation-{index}.pt")


if __name__ == "__main__":
    main()
