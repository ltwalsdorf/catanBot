# Challenger 451: Roads that diversify productive dice totals

At protected middle-game decisions, compare the incumbent action, its highest-scored other legal economic action, and a road that opens a new settlement site better able to withstand the loss of a productive dice number. Value each site's marginal weighted production using a concave per-resource utility on top of the player's existing public production; remove the same number from both portfolios for the stress calculation. This is a diversification proxy, not a prediction of the dice or robber. Require a meaningful improvement over both alternatives, cap the maximum raw-pip tradeoff at two, and exclude near-term road awards and any decision with a legal city or settlement.

Both alternative selectors use the same feature shape. Use the four focal seats, six opponent orders, and champion/Graph/Frozen rivals in ordinary and conservative trading. Select at most one position per board per trading style and compare the actions on shared future tapes. Incumbent play resumes after exactly one intervention. Small paired continuations are conditional diagnostics and do not estimate a candidate's whole-game win rate.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_dice_hedge_rank --output experiments/challengers/451/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_dice_hedge_rank --input experiments/challengers/451/paired.json --output experiments/challengers/451/audit.json
```

## Result

Across 108 fresh boards and 864 source games, a distinct hedging proposal appeared in eight ordinary games on eight boards and six conservative games on six boards. Both were below the predeclared threshold of 12 independent boards per style. No labels, fitted model, holdout, prospective comparison, or release. This measures coverage of the specified proposer, not its win rate. The audit reproduced one exact source menu in each style and checked all saved proposals against the declared thresholds. Full suite: 1,486 tests, one skip, no failures.
