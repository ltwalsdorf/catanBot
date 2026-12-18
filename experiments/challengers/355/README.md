# Challenger 355: Transfer to paid-versus-paid decisions

**Archived.** Neither learned head beat Robust Evolution 70 in paired continuations. This was a single intervention followed by the incumbent's play, not a whole-game policy or a release benchmark.

The prior came from Challenger 354's 192 fit-only paid-versus-wait menus. The new rankers learned from the same 64 fresh paid-versus-paid menus; one predicted the paired win difference from scratch, the other fitted a residual around the historical prior. Census coverage, not outcomes, picked settlement → road and development card → bank trade. The two board-disjoint partitions each contained 72 boards, covering all four focal seats, all six opponent orders, and both ordinary and strict trade regimes. Exact checkpoint and legality checks preserved the incumbent's guaranteed-win sequences. Four matched futures per fit menu and eight per held menu produced 1,280 complete terminal branches.

| Held lineup | Incumbent | Always alternate | Frozen prior | Fresh | Transfer |
|---|---:|---:|---:|---:|---:|
| Ordinary | 80/192 | 61/192 | 77/192 | 79/192 | 79/192 |
| Strict | 76/192 | 71/192 | 72/192 | 74/192 | 74/192 |

Fresh and transfer selected exactly the same five overrides in each regime. The transfer slightly reduced ordinary effect prediction MSE, from 0.06061 to 0.05848; strict MSE rose from 0.02436 to 0.02469. There was no evidence that the transfer improved decisions, so nothing advanced to fresh full-game validation. The audit reconstructs the historical prior, future tape assignment, fit-only heads and held metrics. The training suite ran 1,245 tests with one skip.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_paid_move_transfer --output experiments/challengers/355/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_paid_move_transfer experiments/challengers/355/paired.json experiments/challengers/355/audit.json
```
