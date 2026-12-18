# Challenger 345: Block the leader or spread the robber pressure?

Keep the exact same theft victim when replacing the incumbent's robber hex. Compare a public production score focused on the highest visible scorer (ties resolved by turn order) with a score that considers production denied to the whole field. Both subtract the effect of blocking our own income and account for lifting the old block. Sample only actual legal decisions where the two proposals disagree and a nonfocal player has 5–9 visible points. The same matched random stream gives each arm the same initial stolen card; incumbent resumes after placement. A separate training target subtracts 0.25 when the original visible leader wins by the end of that player's next turn, alongside the focal terminal win.

The census ran 960 complete incumbent games over 60 fit and 60 independent hold boards, all focal seats and six opponent orders, with ordinary and conservative traders. Freeze 72 fit and 48 held menus, four matched future draws per menu. Reuse identical literal placements when proposals overlap the incumbent. The audit verified 1,012 complete branches over 480 matched futures and the exact same initial theft in each comparison.

| Arm | Ordinary wins / 96 | Conservative wins / 96 | Ordinary leader finishes by next turn | Conservative leader finishes by next turn |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 31 | 23 | 2 | 5 |
| Focus on leader | 32 | 25 | 2 | 5 |
| Spread pressure | 34 | 22 | 2 | 6 |
| Terminal ranker | 34 | 22 | 2 | 5 |
| Terminal + deny finish | 34 | 22 | 2 | 5 |

The leader-focused control gained one ordinary and two conservative continuations, but lost two ordinary wins on the first matched tape half and did not reduce the original leader's immediate wins. The learned heads selected exactly the same held moves, changed six ordinary and seven conservative positions, and lost one conservative continuation. No native screen or release. These are conditional continuations, not estimates of whole-policy strength.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_same_victim_field_pressure --output experiments/challengers/345/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_same_victim_field_pressure experiments/challengers/345/paired.json --output experiments/challengers/345/audit.json
```
