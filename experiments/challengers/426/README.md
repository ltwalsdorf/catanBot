# Challenger 426: a whole-game 2×2 strategy league

Test coordinated profiles over complete games, rather than fitting small changes on isolated decisions. Cross two signed factors: economic concentration (production, city resources and development purchases versus diversity and roads), and selective trading (value favorable terms more, penalize helping opponents more, and reduce the base weight of trading). Reverse both factors with reciprocal multipliers. Four corners and the unchanged Robust Evolution 70 center play the same four focal seats and six rotating rival orders. Winning certificates, development timing, rule enforcement, and the rest of the published champion stay fixed. This is a small factorial comparison of targeted profiles, not Ch117's directional-gradient estimator or Ch85's broad league mutation.

Fit on 24 separate boards for each of three lineups: exact Robust Evolution 70 / Graph Imitation / Frozen Planning; those three wrapped to reject net-card giveaways; and exact Robust Evolution 70 / Graph Imitation / Winning Offer 55. The optimizer only sees whole-game wins and excludes unfinished runs. A profile must gain at least two ordinary wins, lose no wins in either other lineup, and gain at least six wins in aggregate. Rank eligible profiles by worst-lineup gain, aggregate gain, then ordinary gain. Only the fixed winner enters 108 fresh boards per ordinary and conservative panel. Passing requires +1.5 percentage points ordinary, no loss conservative, and no unfinished games. Those screens still do not qualify a release: independent mirror and final exact-champion panels would follow.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_factorial_strategy_league --output experiments/challengers/426/league.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_factorial_strategy_league --input experiments/challengers/426/league.json --output experiments/challengers/426/audit.json
```

## Result

1,440 completed fit games across three lineups, 96 games per profile and lineup:

| Profile | Ordinary | Conservative | Winning Offer 55 lineup |
| --- | ---: | ---: | ---: |
| Robust Evolution 70 | 41 | 41 | 32 |
| Economy − / Market − | 43 | 40 | 30 |
| Economy − / Market + | 43 | 38 | 32 |
| Economy + / Market − | 43 | 43 | 29 |
| Economy + / Market + | 40 | 38 | 28 |

Increasing economic concentration while loosening market selectivity gained two fit wins in both ordinary and conservative conditions, but lost three in the separate Winning Offer 55 lineup. No profile met fit requirements. Neither independent screen opened, no selected model was written, and nothing was released. Full suite: 1,431 tests, one skip.
