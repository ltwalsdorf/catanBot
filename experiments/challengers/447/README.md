# Ch447: Gaining access to a legal point build

At protected midgame choices where neither a settlement nor a city is legal now, compare the incumbent's paid move, a different paid option and ending the turn. Sample fresh natural trajectories against the exact incumbent/Graph/Frozen trio, balancing boards, seats, opponent orders and trade styles. Compare all three actions on each common chance tape.

Record the first main decision within eight global turns at which the focal player actually has a legal city or settlement action. This is availability, not execution of a chosen site, and not raw hand affordability. A terminal branch with no encountered opportunity by the observable deadline receives zero for this label. The continuation always uses the unmodified incumbent after the branch action.

Fit separate shared ridge heads for terminal win and the legal-access label. Compare plain terminal scoring, auxiliary-only scoring, and the fixed mixture of terminal score plus 0.25 times access score. An equal-edit terminal control uses the same number of changes as the mixture in each trading style. Fit only on the fitting boards; compare terminal wins and access incidences separately on untouched boards. These conditional outcomes do not estimate full-game strength.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_first_point_access --output experiments/challengers/447/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_first_point_access --input experiments/challengers/447/paired.json --output experiments/challengers/447/audit.json
```

## Result

32 fitting menus and 28 held menus from 54 board seeds per partition. Matched chance produced 1,248 terminal continuations. Among the 112 matched held tapes per style, the alternatives disagreed on later legal access on 48 ordinary and 59 conservative tapes.

| Held chooser | Ordinary wins / 112 | Conservative wins / 112 |
|---|---:|---:|
| Natural | 50 | 42 |
| Always other paid move | 50 | 36 |
| Always wait | 47 | 35 |
| Terminal ranker | 41 | 43 |
| Equal-edit terminal | 45 | 42 |
| Terminal plus access | 46 | 42 |
| Access only | 47 | 36 |

The mixed head made three ordinary and one conservative edits, recovered two ordinary access events versus the equal-edit terminal comparator (76 versus 74), and made identical conservative choices (83 access events). Natural play recorded 76 and 87 access events, respectively. No follow-up whole-game comparison and no release.
