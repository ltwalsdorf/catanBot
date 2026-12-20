# Challenger 435: legal economic proposals from different bot architectures

At actual Robust Evolution 70 decisions, compare its natural action, its best cross-kind economic alternative by heuristic score, and a different legal cross-kind nomination from Graph Imitation or Frozen Planning. Fresh, deterministically seeded nomination engines see the focal view and inherit no observations or rival hands. Both alternatives must clear the same incumbent-score window and give different public economic afterstates. Certified wins and closeouts are protected. The nominating policy does not play the rest of the game.

Use independent, equal opportunity quotas by donor and trading regime, all four seats and all six rival orders, with exact Robust Evolution 70, Graph Imitation and Frozen Planning as actual opponents. Use board-disjoint fitting and holdout and pair all three continuations on the same tapes. Fit the same ridge architecture separately to score and donor proposals. Both heads can keep the natural move. This is a terminal-continuation diagnostic, not a prospective win-rate estimate.

```sh
mkdir -p experiments/challengers/435
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_cross_architecture_proposals --output experiments/challengers/435/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_cross_architecture_proposals --input experiments/challengers/435/paired.json --output experiments/challengers/435/audit.json
```

## Result

The fitting census followed 576 natural trajectories across 72 boards. Before outcomes were opened, the fixed design required 12 independent selected boards per donor and trading regime.

| Nomination engine | Ordinary games / boards | Conservative games / boards |
| --- | ---: | ---: |
| Graph Imitation | 46 / 35 | 41 / 31 |
| Frozen Planning | 8 / 8 | 9 / 9 |

Graph Imitation produced more qualifying distinct proposals. Frozen Planning did not support the balanced labeling design, so the run stopped without terminal forks or fitting. These counts measure proposal coverage, not how well either donor's proposals play. No new release or Pages changes.

Graph Imitation nominated a different action kind from the score alternative in 11 ordinary and 14 conservative trajectories; its other qualifying nominations changed the action endpoint, not the kind. All qualifying Graph nominations were roads or maritime exchanges. These outcome-free counts support separating across-kind nominations from within-kind alternatives in a new experiment rather than lowering this run's Frozen Planning quota.

Full suite: 1,447 tests, one skipped, no failures. The audit reconstructed coverage and replayed four donor- and trade-regime cases.
