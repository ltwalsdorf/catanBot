# Challenger 440: Settlement frontiers with a fallback

From a protected midgame menu, compare the natural move, its highest-scored legal alternative and a separate proposal from public settlement geometry. A reserve proposal improves the best own site left after any one opponent builds an immediately reachable settlement. A denial proposal reduces the sum of reachable rival best-site pip counts. A rival needs at least four cards for either calculation; the forecast does not see resource composition, and does not predict that the rival will actually build. Count only legal settlements connected to an existing road in the simulated postmove geometry. The incumbent's funded city or settlement and certified lines are protected. The comparator uses the same allowed menu and may select another endpoint of the same action kind.

Collect fit and held samples on disjoint boards, exact incumbent/Graph/Frozen opponents with four focal seats, six orders and both trading styles. Require independent board quotas for both nomination strata; a board contributes at most one selected menu per regime. Compare three legal interventions on the same future tapes, unchanged incumbent play after one edited move. Fit the same model shape and regularization separately for the score and frontier alternatives; match edit counts within each stratum for the control. Conditional rollout figures, if available, do not estimate whole-game win rate.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_frontier_reserve_rank --output experiments/challengers/440/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_frontier_reserve_rank --input experiments/challengers/440/paired.json --output experiments/challengers/440/audit.json
```

## Result

The fitting census covered 78 fresh boards and 624 natural source games. A distinct reserve nomination appeared in 10 ordinary games on 10 boards and 13 conservative games on 12 boards. Neither trading style produced a distinct denial nomination beyond both natural and score alternatives. With no support for the denial stratum, the preregistered quota stopped the run before fitting, outcome labels or held boards. This says nothing about the reserve proposal's win rate. The archive audit reproduced the ordinary and conservative reserve prefixes. Full suite: 1,458 tests, one skip, no failures.
