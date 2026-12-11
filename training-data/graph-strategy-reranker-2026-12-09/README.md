# Graph strategy reranker rollout data

Generated from simulated catanBot games on December 9, 2026. This directory contains data and evaluation reports, not model weights.

- `strategy-rollouts.json`: 500 usable board positions and 23,160 simulated continuations. The other 25 board entries contain no usable position.
- `graph-strategy.json`: training configuration, board splits, checkpoint and dataset hashes, and epoch metrics.
- `graph-strategy-tournament.json`: held-out mixed-opponent benchmark. Each of three policies played 3,024 games on 756 boards, rotating through all four seats.
- `graph-strategy-tournament-decisions.json`: action audit comparing the reranker with the original graph model.

The reranker won 8.37% of its games versus 44.51% for original graph and 50.53% for frozen planning. This is an experiment record, not a recommendation to promote the reranker.

Dataset SHA-256: `0bf8dbddd9598c77b9fae2fe9c0a3a641defd209cc5f10e85710fd78b22caf8e`.
