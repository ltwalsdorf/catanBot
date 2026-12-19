# Challenger 387: learn when to use the frozen ranker from whole games

Use the pinned raw ranker from Challenger 386 to choose among the exact same legal menu options. Compare four activation rules in full games: early visible standing, late standing, all eligible standing, and a higher margin threshold. Allow at most one replacement per focal turn. Funded points and guaranteed wins cannot be replaced. The other policies, exact incumbent rival, board and chance are matched, and every board is played from all four seats, using both ordinary and conservative trading.

Selection on 960 fitting games maximized the worse of the two paired win rates with a smaller mean-gain bonus and minimum exposure. Early and late tied and the fixed tag ordering selected late. That arm tied the incumbent in ordinary fitting and lost two conservative fitting wins. Freeze the choice, then compare with the incumbent and a control using the same activation rule on its own evolving state, but taking the incumbent's top alternative rather than the ranker's choice.

| Untouched full games | Incumbent | Learned ranker | Same gate, top alternative |
|---|---:|---:|---:|
| Ordinary | 57/144 | 56/144 | 57/144 |
| Conservative | 34/96 | 32/96 | 33/96 |

The ranker activated 46 times across 32 ordinary held games and 24 times across 17 conservative held games. The control edited the same number of games in each regime (51 and 22 total changes). The ranker lost one win to that control in each regime. These were 720 completely played held games across the three arms; no release or progression to the larger validation panels. The independent audit verified the simulation schedule, fit selection and held summaries. 1,319 tests ran, one skipped.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_ranker_trust_policy --output experiments/challengers/387/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_ranker_trust_policy experiments/challengers/387/paired.json experiments/challengers/387/audit.json
```
