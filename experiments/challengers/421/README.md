# Challenger 421: paid-road portfolios under one rival claim

At actual paid-road decisions, compare the incumbent edge, the highest nominal two-site portfolio, and an edge preserving the most valuable new settlement option against an explicit adverse board change. Candidate values use actual board geometry and exchange no hidden information. For each road, consider no rival placement and each single geometrically legal settlement a rival could reach with roads already on the board. A candidate preserves its already built edge; after the hypothetical rival placement, recompute immediately reachable sites and sites requiring one more board-legal edge. Only sites identified in the unblocked baseline for that candidate count. The survival proxy is the worst remaining best-site value, with mean value as a tie-break; this is not a prediction that the rival can afford or will make that placement. Compare distinct equal-cost edges only and require that the survival proposal genuinely improves the nominal portfolio's lower bound.

The previous road-portfolio shortlist valued a second productive endpoint without explicitly invalidating a correlated group of sites with a single claim. This design recomputes the loss, including distance-rule effects and disrupted paths. No future commitments are imposed after the chosen first road. Full continuations use the exact live policy and matched future randomness. Both rival styles include the incumbent, Graph Imitation and Frozen Planning. Fit and held seed bands are separate; the gate requires a learned selector to edit at least four choices, beat every fixed arm, and not lose either tape half in either style. This paired diagnostic is not prospective release validation.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_response_survival --output experiments/challengers/421/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_response_survival experiments/challengers/421/paired.json --output experiments/challengers/421/audit.json
```

## Result

The 84-board fit and held bands each contributed 672 natural trajectories. The frozen plan used 72 fitting and 48 held menus, yielding 480 paired tapes and 1,440 terminal branches. The archived protocol models the rival claim *after* the chosen road exists; an abandoned ordering variant was not used to fit or select this result.

| Held style | Exact anchor | Nominal portfolio | Claim survival | Learned selector |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 53/96 | 49/96 | 50/96 | 51/96 |
| Conservative | 39/96 | 33/96 | 34/96 | 39/96 |

The survival edge beat the nominal portfolio by one win per style but lost to the incumbent in both. The selector edited eight and seven decisions, including five and four survival choices, and did not beat the incumbent. No prospective screen, release, or Pages changes. The repository suite ran 1,414 tests with one skip.
