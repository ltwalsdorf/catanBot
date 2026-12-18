# Challenger 359: Play a mature development card or spend resources?

**Archived.** The richer ranker scored fewer held wins than the incumbent and the smaller ranker. No whole-game screen or release.

From 1,344 exact incumbent source games, the decision census selected 64 fit and 48 held menus spanning two opposite directions: play a mature card now versus take a funded action, and vice versa. All four playable card types had coverage, though the funded-to-play direction was mostly Knight or Monopoly. The fit and held board bands did not overlap. The legal masks excluded pre-roll actions, uncertified moves were replayed exactly, and certified winning sequences remained untouched. Both branches returned to the incumbent immediately. Four fit and eight held tapes per menu yielded 1,280 terminal branches.

Both heads knew the two action types, incumbent score margin, game phase context and hand size. The richer model added card age, stock, competing mature types, award proximity, card payload and resource-recipe features.

| Held regime | Incumbent | Always other move | Basic | Rich |
|---|---:|---:|---:|---:|
| Ordinary | 84/192 | 73/192 | 84/192 | 82/192 |
| Strict | 94/192 | 90/192 | 94/192 | 91/192 |

The richer head disagreed with the basic head on two positions per regime. A diagnostic chose the alternate when it won more on one tape half, then scored that choice on either the same half or the opposite half and repeated in reverse. Apparent fit/held gains of +8/+17 became −6/−1 across halves, and only one held observation favored the alternate in both halves. This measures the instability of per-position estimates at these tape counts, not the ceiling for a model trained across positions. It did not change fit, qualification, or site publication. The audit rebuilt the fit heads and held aggregates; 1,257 tests ran with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_mature_card_opportunity --output experiments/challengers/359/paired.json
python -m training audit_mature_card_opportunity experiments/challengers/359/paired.json experiments/challengers/359/audit.json
```
