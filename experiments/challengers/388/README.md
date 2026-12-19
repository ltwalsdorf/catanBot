# Challenger 388: two competing point projects

Select one geometrically accessible settlement and one upgradable city site from the initial public state. Keep the incumbent action and two exact legal competitors, ensuring the menu includes different resource commitments: at least one choice reduces the city deficit at the expense of the settlement deficit relative to another choice. Preserve immediate points, funded structures and winning sequences. With identical future chance tapes, the incumbent naturally continues each branch. We label the first exact target it actually completes by eight turns, or neither.

Both compact heads see the same features and paired terminal records. One ranks by terminal outcome only; the other adds a small predicted completion bonus across the two exact targets, whose race labels are mutually exclusive. The bonus is an auxiliary signal, not a release condition.

The census used 72 fit and 72 untouched boards, all four seats and both trading styles, yielding 1,152 source trajectories or prefixes. There were 44 fitting and 36 held menus, each with three arms, for 1,176 complete terminal continuations. All fit coefficients froze before held outcomes. The audit reproduced sampling, model and held aggregates; 1,321 tests ran, one skipped.

| Held regime | Incumbent | First alternate | Terminal only | Project auxiliary |
|---|---:|---:|---:|---:|
| Ordinary | 58/108 | 47/108 | 55/108 | 55/108 |
| Conservative | 49/108 | 48/108 | 47/108 | 48/108 |

A target completed first in 73 ordinary incumbent futures versus 62 for the project-augmented selector. In conservative play the counts were 71 versus 61. The augmented selector differed from terminal-only on five ordinary and one conservative menu; it did not outperform the incumbent. No larger screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_competing_project_rank --output experiments/challengers/388/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_competing_project_rank experiments/challengers/388/paired.json experiments/challengers/388/audit.json
```
