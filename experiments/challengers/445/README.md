# Ch445: City and settlement three-action coverage

Ch444's first qualifying menus overwhelmingly featured roads, development-card purchases, and maritime exchanges. This follow-up samples later menus with a legal city or settlement, a different non-point paid choice, and waiting. It records the first legal menu in each point-family and incumbent-choice role per trajectory. The focal player has 4–7 points; the existing menu filter excludes near-finish and certified decisions. Choices are nominated from the acting player's view and do not use outcome labels.

Require independent board coverage in both trader styles, with examples where the point action is natural and where it is the alternative. Choose eligible families from fitting-board support alone. If held-out boards do not independently support those families, or if a strictly board-distinct matched sample cannot be selected, stop without training on outcomes. When both folds qualify, compare the shared-utility heads on the exact same three common-chance branches. The shared metric keys `paid` and `wait` refer to fixed option slots 1 and 2 in this experiment, not necessarily specific action types when ending was the natural action. These diagnostics do not estimate prospective policy win rate.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_point_triads --output experiments/challengers/445/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_point_triads --input experiments/challengers/445/paired.json --output experiments/challengers/445/audit.json
```

## Result

The fitting census covered 576 natural trajectories on 72 boards. The incumbent naturally chose a city in a qualifying three-action menu on 67 ordinary and 66 conservative boards. It naturally chose a settlement on 71 boards in each style. Neither family had an independently supported case where the point move was an alternative to the incumbent's choice: zero eligible boards per family and style under this experiment's filters. This is not evidence that legal point builds are never passed up in other contexts.

The preregistered support gate stopped the run before collecting held boards or any terminal labels. No coefficients were fitted and no model was released. Two whole natural sources independently replayed exactly.
