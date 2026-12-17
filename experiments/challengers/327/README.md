# Challenger 327: pooled fit-only economic move outcomes

Rather than train another small ranker on a single narrow experiment, this run consolidates archived fitting examples from Ch319, Ch324, Ch325 and Ch326. It excludes all earlier held boards, two-action commitments, and predecessor-policy continuations. The selected historical arrays are checksum-pinned. Duplicate ordered action pairs at the same source decision must agree exactly on tape IDs and outcomes before their provenance is merged.

Each retained move replays from the actual source board, order, focal seat and opponent regime. The replay must reproduce the exact incumbent action and validate both legal actions before rebuilding a common public immediate-state representation. It accesses the focal hand and public data, not hidden opponent cards. Multiple alternatives at one menu share fitting weight; fitting balances the four archives and both regimes. Both compact and state-context ridge models predict a paired terminal effect.

The leave-one-archive-out diagnostics are internal to the pooled fitting data and can help choose a representation. They are not fresh whole-game results. Each contrast is scored separately, and the metrics therefore do not estimate the wins of a playing policy selecting only one move per menu. Any eventual prospective policy must make that single choice, protect incumbent guaranteed wins, and pass the independent release gates.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_pooled_economic_rank --output experiments/challengers/327/pooled.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_pooled_economic_rank experiments/challengers/327/pooled.json experiments/challengers/327/audit.json
```

## Audit and internal result

The four fitting archives yielded 551 imported comparisons, or 549 distinct ordered action pairs after two exact merges. Replays verified 2,700 matched futures. The larger model with public state context had higher mean squared error than always predicting zero paired advantage in seven of eight archive-by-regime holdouts. The compact model was more stable but seldom crossed the preset decision margin. These are conservative diagnostics on historical fit data, not a fresh result. The archive preserves both fitted models and the replayed corpus so the next iteration can test a prespecified selection rule or improve the learning target without relabeling old holdouts. No Pages change or release.
