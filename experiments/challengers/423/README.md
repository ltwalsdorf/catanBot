# Challenger 423: fit-only neighbors for economic move ranking

Test whether similar public positions help predict the effect of substituting a score-near, legal action from a different economic family. Reuse Ch414's candidate generator, not its boards or labels. Protect winning certificates, mature finishes, and moves outside the experiment. Use balanced quotas across early, middle, and late games, paid-versus-paid and spend-versus-wait menus, and ordinary and conservative trading. Rivals are exact Robust Evolution 70, Graph Imitation, and Frozen Planning with seat and order rotation. Paired futures continue with the exact champion at the focal seat after the first move.

Compare the same pooled ridge with and without a neighborhood correction. Store the fit residual in each donor; standardize using fit-only scales. Find up to 12 donors in the same trading regime and menu family, penalize cross-stage distance, exclude the query's board and count each donor board only once. Weight by inverse squared-feature-distance plus one, with four pseudo-observations at zero residual to shrink corrections in sparse neighborhoods. The negative control rotates fit residuals within each trading regime, menu family, and stage, and otherwise uses identical distances, shrinkage and support. The decision threshold is fixed at +0.04 estimated win probability. No test-board tuning.

The gate requires changing at least six choices versus each control in both trading regimes, exceeding all reference win totals by two or more per regime, and avoiding losses versus the anchor in either matched tape half. This is a diagnostic fork experiment, not a full-game release test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_neighborhood_move_rank --output experiments/challengers/423/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_neighborhood_move_rank --input experiments/challengers/423/paired.json --output experiments/challengers/423/audit.json
```

## Result

84 boards and 672 natural source trajectories per split yielded 96 fit and 72 held decision menus. There were 816 matched tapes and 1,632 terminal continuations.

| Held trading regime | Anchor | Always alternate | Pooled ridge | Local correction | Rotated control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 105/216 | 96/216 | 99/216 | 95/216 | 95/216 |
| Conservative | 85/216 | 89/216 | 85/216 | 83/216 | 84/216 |

Local corrections changed 14 and 5 menus from the anchor, 8 and 4 from the pooled ridge, and just 1 and 3 from rotated corrections. The local head predicted outcomes less accurately than ridge in both groups and won fewer continuations. Neither proximity nor extra capacity demonstrated a benefit. No prospective screen, model release, or site changes. Full suite: 1,420 tests, one skipped.
