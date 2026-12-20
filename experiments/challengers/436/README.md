# Challenger 436: Graph nominations within and across action kinds

After Ch435's outcome-free census, test Graph Imitation nominations on new, board-disjoint fitting and held samples. In one stratum Graph and the planner's highest-scored legal alternative recommend the same kind of action at different endpoints; in the other they recommend different action kinds. Both must differ in kind from the natural move and pass the same protection, score, and legality checks as Ch435. The adviser is freshly seeded and gets only the acting player's view, not rival hands or a forecast of future draws. Only the first intervention can change; all policies thereafter use the incumbent.

Balance each stratum and both trading regimes, rotating through all four focal seats and six opponent orders. Each selected board contributes at most one menu per regime and fold. All three interventions use the same future tape. Freeze separate, identically regularized heads before starting held evaluation, and compare also to an edit-count-matched score head within each held stratum and trading regime. The outcome is conditional on the sampled legal forks; a diagnostic pass would only open a separate prospective comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_graph_proposal_strata --output experiments/challengers/436/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_graph_proposal_strata --input experiments/challengers/436/paired.json --output experiments/challengers/436/audit.json
```

## Result

Each fold supplied 864 natural source trajectories. Admission quotas held for both trading regimes and both nomination strata. The 40 fitting and 32 held menus yielded 1,680 complete conditional continuations. Counts are wins on 160 matched held tapes per lineup.

| Held lineup | Natural | Always score | Always Graph | Fitted score | Edit-matched score | Fitted Graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 54 | 59 | 53 | 55 | 54 | 54 |
| Conservative | 56 | 49 | 53 | 49 | 50 | 55 |

The fitted Graph head made no ordinary edits. Its four conservative edits recovered five wins relative to the equal-budget score head but still finished one win behind the natural move. This did not clear the diagnostic gate; no prospective win-rate comparison or release. Full suite: 1,450 tests, one skipped, no failures.
