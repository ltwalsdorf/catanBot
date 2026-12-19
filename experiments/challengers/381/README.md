# Challenger 381: settlement options reachable after one more road

Compare the incumbent's actual paid road against its highest-scoring distinct paid road with the same resulting Longest Road length below five. Both roads have the same card price. Neither spends over an immediately funded settlement or city or displaces a certified winning sequence. The alternate must change the set of settlement sites directly accessible or accessible after one more legal road. We did not require access to a port.

Both ridge models see literal score difference, standing, hand, settlement deficit and immediately reachable production options. The extended model also sees unique sites one more road away, their best production and resource variety, and the number of outgoing roads opening sites. These are board-legal opportunities, not predictions that the extra road can already be paid for.

The source panels covered 72 disjoint boards each, four seats and two trading regimes: 1,152 source trajectories or prefixes. Fitting found 236 ordinary and 229 conservative qualifying first menus; held found 232 and 236. The balanced sample took 22 disjoint boards per regime for fitting and 18 per regime for held, allowing a board to be used in both trading regimes within a fold. There were 784 complete terminal continuations (two branches per chance tape), with the model frozen before generating held labels.

| Held regime | Incumbent | Always alternate | Direct model | Catchment model |
|---|---:|---:|---:|---:|
| Ordinary | 50/108 | 51/108 | 53/108 | 54/108 |
| Conservative | 31/108 | 33/108 | 32/108 | 33/108 |

The extended model edited only four menus per regime and disagreed with the direct model on two each. It tied the always-alternate control under conservative trading and lost ground in the first conservative tape half (13 vs 14 incumbent and direct). This was below the predeclared gate and is not an overall win-rate estimate. No release or prospective full-game screen. The audit reproduced sampling, fit and held aggregates; 1,308 tests ran, one skipped.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_catchment_rank --output experiments/challengers/381/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_catchment_rank experiments/challengers/381/paired.json experiments/challengers/381/audit.json
```
