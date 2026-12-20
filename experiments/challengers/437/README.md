# Challenger 437: Joint production and point funding

Compare three legal actions: the incumbent move, its highest-scored alternative of a different kind, and a distinct alternative chosen for the chance to fund a city or settlement. The new proposer computes receipts jointly across resources over two ordinary independent dice rolls, depleting the shared bank after the first roll. It uses the acting player's hand and publicly visible buildings, ports, robber, and bank. Credit a point built immediately; ignore future trading, robber moves, discards, development-card effects, and intervening construction in the funding forecast. The *terminal labels* are regular simulated games and include those mechanics. The proposer cannot replace an already funded city or settlement chosen by the incumbent, and certified wins are protected.

Use disjoint fitting and held boards, all four focal seats and balanced orders of exact Robust Evolution 70, Graph Imitation, and Frozen Planning. Mandate independent board quotas for investment and liquidity proposals in both trading regimes. Compare separately fitted ridge heads on the same features and matched tapes, along with a score-head control allowed the same number of edits. A pass can only advance to the separately required 1,008-game-per-policy, per-lineup comparison. This is not a prospective win-rate test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_joint_receipt_rank --output experiments/challengers/437/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_joint_receipt_rank --input experiments/challengers/437/paired.json --output experiments/challengers/437/audit.json
```

## Result

The outcome-free fitting census sampled 480 games: 60 boards across both trading regimes and four seats. Ordinary games yielded investment proposals on 4 distinct boards and liquidity proposals on 57. Conservative games yielded investment proposals on 2 boards and liquidity proposals on 57. Both investment cells fell below the predeclared eight-board quota. The run stopped before fitting, generating outcome labels, or opening any held boards; these counts say nothing about win rate. The census supports a preregistered liquidity-only follow-up on new boards, without implying its proposals win more games.

Full suite: 1,452 tests, one skip, no failures. The archive audit reproduced four exact census prefixes.
