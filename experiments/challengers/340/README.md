# Challenger 340: Rank moves after an earlier randomized spend

From identical initial source conditions, follow either the incumbent or a policy that changes exactly one earlier paid move. Pick that earlier alternative uniformly by seeded hash from one highest-prior legal action in each different paid family, then immediately return to the incumbent. On the next focal own turn only, collect genuinely available cross-family comparisons in both source conditions. This differs from switching opening policies or learning from cumulative full-game rewards: the recorded source intervention is one exact midgame action, before the later decision to be ranked. The carried hand, observed events and board are whatever the simulator actually produces.

There were 2,304 scheduled source trajectories on 72 fit and 72 disjoint held boards, all seats and six orders across ordinary/conservative opponents and control/intervened prefixes. Both prefixes reached the common earlier trigger in 569 source pairs per fold. Before opening terminal outcomes, the coverage census supported settlement versus road and development purchase versus bank trade in all four cells. Freeze 96 fit and 64 held menus, balanced by direction, regime and prefix; 11 of 48 fit pairs and 6 of 32 held pairs matched the exact source conditions. The others are direction/regime matched, not identical positions. Four matched future streams compare the two legal alternatives within each menu, for 1,280 complete continuations.

Compare a ranker fitted only on unchanged sources with a pooled fit and a conservative selector requiring two separately fitted prefix models to agree. Freeze all weights before opening holdout labels.

| Held opponent regime / prefix | Incumbent | Always alternate | Control-only ranker | Pooled ranker | Agreement selector |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary / unchanged | 35 | 29 | 34 | 33 | 35 |
| Ordinary / earlier spend changed | 27 | 26 | 24 | 26 | 27 |
| Conservative / unchanged | 37 | 29 | 34 | 37 | 36 |
| Conservative / earlier spend changed | 38 | 29 | 34 | 38 | 38 |

Win counts are out of 64 matched continuations per cell/arm, not whole-policy win rates. Agreement cut overrides to 7 of 64 menus but did not improve any cell versus the incumbent. More varied starting states alone were insufficient for these two alternative action families. No native whole-game screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_prior_spend_transfer --output experiments/challengers/340/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_prior_spend_transfer experiments/challengers/340/paired.json --output experiments/challengers/340/audit.json
```
