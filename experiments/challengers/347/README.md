# Challenger 347: Two uses for Year of Plenty

Compare the exact incumbent two-card Year of Plenty bundle with two legal alternatives: one prioritized for an immediate city or settlement, and one prioritized for a sequentially funded pair of different project types containing at least one city or settlement. Each bundle spends the same development card and receives exactly two resources from the finite bank. The simulated project enumerator pays for the first action and checks the second on that resulting hand and board, without assuming a trade or a known development draw. No existing funded direct point, no pre-roll use, and no overrides to certified winning lines or sampled same-turn winning projects. Neither project is forced after the initial payout.

The census ran 1,632 incumbent source trajectories across 102 fit and 102 disjoint hold boards with all seats, six opponent orders, and both trading regimes. The two proposals disagreed in 20 selected fit and 21 held menus meeting the predeclared support floor. Fit the compact ranker on paired terminal differences, then freeze it and open held outcomes. Four matched futures per menu yielded 384 distinct complete branches on 164 matched futures after exact duplicate reuse.

| Arm | Ordinary wins / 48 | Conservative wins / 36 | Ordinary exact mixed pair realized | Conservative exact mixed pair realized |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 25 | 19 | 4 | 12 |
| Immediate point | 25 | 19 | 0 | 4 |
| Jointly funded mixed pair | 23 | 15 | 20 | 24 |
| Learned ranker | 21 | 20 | 8 | 16 |

Exact mixed pair completion means both nominated actions occurred on the same turn, not necessarily consecutively or in the proposed order. The mixed payout completed more pairs, but every arm built the same total number of direct points in each regime (48 ordinary and 40 conservative). It won fewer continuations. The ranker changed only three ordinary and one conservative held menus and did not qualify. No native whole-game screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_plenty_paid_pair_rank --output experiments/challengers/347/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_plenty_paid_pair_rank experiments/challengers/347/paired.json --output experiments/challengers/347/audit.json
```
