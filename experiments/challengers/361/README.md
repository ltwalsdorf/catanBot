# Challenger 361: Does the move change the winner?

**Archived.** Separating outcome changes from whom they favor slightly reduced held squared prediction error, but the model never overrode the incumbent on held positions. It did not advance.

The experiment reused the mature development-card versus funded-move decision design on fresh 84-board fit and held bands. The balanced source census played 1,344 games. Both rankers used identical legal menus, public features and margins. The two-part ranker estimated the probability that the alternate changed the focal player's win outcome, then the probability that the change helped rather than hurt. Its expected move effect was their signed product. The first head included every tape; the second used only the cases where exactly one move won. This preserved both directions and the natural frequency of no-change outcomes. The baseline fit signed win differences directly.

There were 72 fit menus with six tapes each and 40 held menus with eight, for 1,504 terminal branches. In fit, the alternate hurt/tied/helped on 26/169/21 ordinary tapes and 25/163/28 strict tapes.

| Held regime | Incumbent | Always alternate | Ridge | Two-part |
|---|---:|---:|---:|---:|
| Ordinary | 67/160 | 68/160 | 67/160 | 67/160 |
| Strict | 57/160 | 44/160 | 56/160 | 57/160 |

The paired-effect squared error went from 0.01952 to 0.01830 in ordinary games and from 0.04085 to 0.04042 in strict games. The learned change probability, however, was less accurate than a constant fit-rate baseline by Brier score in both regimes. The model made zero held overrides, compared with one per regime for ridge. This is not a playable improvement. The audit rebuilt the fitted heads, held results and sign counts; 1,261 tests ran with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_paired_outcome_hurdle --output experiments/challengers/361/paired.json
python -m training audit_paired_outcome_hurdle experiments/challengers/361/paired.json experiments/challengers/361/audit.json
```
