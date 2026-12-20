# Challenger 455: Learn which alternative is better

From a natural trajectory, pick legal three-action economic menus containing the incumbent move, the best other action kind, and the next different action kind. Include road, development-card purchase, maritime trade, and waiting. Protect certified lines, point purchases, and awarded points. Balance by focal score (4–5 and 6–7), three-action direction, seat, and opponent order, with at most one decision per board per trade style in the labeled sample. Fit and held boards are disjoint.

Test shared linear action utility learned from (a) each alternative versus natural or (b) those same comparisons plus alternative versus alternative. Keep total regression weight per menu constant. Adding the third contrast changes the loss geometry; it does not create independent labels or buy more rollouts. Fit both on matched terminal continuations after one intervention and compare exact same heads at equal edit counts as well as the fixed choices. Outcomes here are conditional tests rather than prospective full-game comparisons.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_menu_relative_rank --output experiments/challengers/455/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_menu_relative_rank --input experiments/challengers/455/paired.json --output experiments/challengers/455/audit.json
```

## Result

Both score stages met the coverage quotas on 60 fresh boards per fold. There were 32 fitting and 24 held menus, each on a distinct board within its trading style, and 1,152 complete conditional branches. Each held row represents 96 tapes per policy.

| Held style | Natural | Fixed top | Fixed runner-up | Fitted anchor contrasts | Edit-matched | Fitted all pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 54 | 53 | 49 | 48 | 51 | 53 |
| Conservative | 40 | 40 | 36 | 41 | 40 | 44 |

The all-pairs model and equal-budget control differed on two decisions per style, but never chose different alternatives when both edited. The effect here is which decisions get edited, not evidence of better ranking between two alternatives. The all-pairs model also fell short of natural play in ordinary continuations. No prospective comparison or release. The audit reproduced eight terminal triplets, the complete fit, and the archive tallies. Full suite: 1,498 tests, one skipped.
