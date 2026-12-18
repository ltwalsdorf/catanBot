# Challenger 356: Joint paid-action ranking

**Archived.** The joint action-utility ranker improved the strict-trader diagnostic but underperformed Robust Evolution 70 and the separate heads in ordinary play. It did not qualify for a fresh whole-game screen or publication.

On 1,152 source games from disjoint fit and held board bands, the census located exact same-position settlement / road / development card and city / bank trade / development card menus. Both alternatives and the incumbent move used the same future dice, hidden cards, and theft seed on each tape. Four futures per fit menu and eight per held menu produced 1,920 complete terminal branches over 64 fit and 48 held menus. All three branches continued with the incumbent, so these are conditional intervention results, not whole-game policy results.

The separate models fit two incumbent-relative heads. The joint model fit one public-context-dependent action utility from the same labels, including the dependent alternative-versus-alternative contrast. Each menu received equal weight, and the third contrast was not counted as additional simulated data. Both rankers required the same predicted margin and excluded winning certificates.

| Held regime | Incumbent | Separate heads | Joint utility |
|---|---:|---:|---:|
| Ordinary | 90/192 | 91/192 | 89/192 |
| Strict | 75/192 | 83/192 | 84/192 |

The joint model chose eight and seven overrides respectively; it disagreed with the separate heads on three ordinary and five strict menus. The two halves repeated the strict improvement versus the incumbent, but neither showed a joint-utility gain over separate heads in ordinary games. The audit rebuilt the board partitions, tape seed assignment, fit-only rankers and every held aggregate. The training suite ran 1,247 tests with one skip.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_joint_paid_menus --output experiments/challengers/356/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_joint_paid_menus experiments/challengers/356/paired.json experiments/challengers/356/audit.json
```
