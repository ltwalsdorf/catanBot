# Challenger 357: Joint ranking across two trade futures

**Archived.** Fitting the ordinary and strict tails separately and selecting by the worse prediction did not improve on Robust Evolution 70 across trading conditions. No whole-game screen or release.

From 1,152 exact incumbent source games, 48 fit menus and 32 held menus contained the same legal choices studied in Challenger 356: settlement / road / development card and city / bank trade / development card. Each exact prefix and future tape was replayed with all three actions under ordinary and strict opponent reactions, with a common dice, deck, and theft seed. In total, 2,304 terminal branches completed. The trade veto only affected opponents in the strict tail; the focal policy and board prefix stayed fixed. Both learned choice rules used the same frozen heads and margin. One averaged the two predictions; the other took the lower of the two for each alternative. Neither chose using the future trading regime.

| Prefix → tail | Incumbent | Mean | Lower bound |
|---|---:|---:|---:|
| Ordinary → ordinary | 45/96 | 44/96 | 45/96 |
| Ordinary → strict | 39/96 | 38/96 | 39/96 |
| Strict → ordinary | 41/96 | 41/96 | 41/96 |
| Strict → strict | 39/96 | 41/96 | 41/96 |

A veto happened on at least one action branch in 175 of 192 held tapes. The vector of terminal wins changed on 77 tapes. The empirical best move changed on 13 of 32 menus using incumbent-first tie-breaking. The lower-bound rule made no ordinary-prefix overrides and made the same five strict-prefix overrides as the mean. That is insufficient evidence for a more robust playable policy. The audit rebuilt the coverage, heads, and held aggregates; 1,249 tests ran with one skip.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_crossed_joint_menus --output experiments/challengers/357/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_crossed_joint_menus experiments/challengers/357/paired.json experiments/challengers/357/audit.json
```
