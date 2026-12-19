# Challenger 404: exact same-turn follow-up options

Compare two legal-move rankers on identical decisions. One sees the immediate action and its direct state change. The second also sees the difference in affordable follow-up moves after each action, including unique successor states, available builds, port rates, and remaining development-card stock. It cannot use an unrevealed development card or make a follow-up after ending the turn.

The rankers fit on 329 decisions from 42 boards and were frozen before auditing 48 separate boards. Three paired terminal tapes per decision give 4,278 continuations. The added features differed on 87 ordinary and 79 conservative held menus.

| Held style | Menus | Neutral MSE | Immediate MSE | Follow-up MSE | Immediate / follow-up paired win delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 192 | 0.09664 | 0.10035 | 0.09951 | −3 / −1 |
| Conservative | 192 | 0.08333 | 0.08716 | 0.08775 | −3 / −1 |

The follow-up ranker still lost wins on its proposed changes, and neither model beat predicting no win-rate change. These are decision-level comparisons, not full-game win rates. No release.

`OPENBLAS_NUM_THREADS=1 python -m training train_exact_followup_options --output experiments/challengers/404/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_exact_followup_options experiments/challengers/404/paired.json`
