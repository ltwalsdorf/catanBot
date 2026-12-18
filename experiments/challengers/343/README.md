# Challenger 343: Learn only the part of a win signal that repeats

From actual incumbent main-turn positions, freeze multi-family legal menus containing the incumbent and one representative each of available build, buy, bank or wait alternatives. Do not use any rollout outcomes to shortlist a candidate. For each literal action, measure terminal outcomes on two blocks of four independent future draws, matched across all actions within the menu. After the first action, the exact incumbent plays every branch.

Fit two identical compact ridge rankers from disjoint training boards. The mean target averages the paired terminal difference across all eight draws. The consistent target keeps the common direction and smaller magnitude only when both blocks strictly agree; otherwise it uses zero. It treats defensible losses symmetrically with gains. Both rankers use the same features, regularization, training menus and 0.035 change threshold. The held fold is separately seeded and frozen before labeling.

The census ran 576 incumbent trajectories across 36 fit and 36 disjoint held boards, all focal seats and six opponent orders in both regimes. There were 80 fit and 64 held menus; 3,832 complete branches ran across 1,152 matched future draws.

| Regime | Fit alternatives | Fit consistent gains / losses | Held alternatives | Held consistent gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 93 | 6 / 9 | 77 | 6 / 12 |
| Conservative | 90 | 2 / 5 | 75 | 1 / 17 |

On held positions, the ordinary and conservative panels contained 10 and 6 opposite-sign comparisons, and 49 and 51 with at least one tied block. A tie is sparse evidence, not proof that the move has zero value. Neither head changed a held decision. Both tied the exact incumbent at 112/256 ordinary and 141/256 conservative continuations. The fit had too few jointly positive alternatives to establish a better policy at the fixed threshold. No native screen or release. The unchanged decisions are not evidence that either learned model improved whole-game results.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_consistent_pair_targets --output experiments/challengers/343/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_consistent_pair_targets experiments/challengers/343/paired.json --output experiments/challengers/343/audit.json
```
