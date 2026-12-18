# Challenger 365: Rank the second setup road using the starting hand

**Archived.** The funding-aware ranker lost three wins against ordinary traders and tied against strict traders. No full-game screen or release.

The test held both starting settlement sites fixed, then compared the incumbent's second setup road with another legal road from that same settlement. Later placements were made by unchanged opponents. At the decision, the model only knew the current draft board and resources actually awarded by the second settlement. The geometry control evaluated one- and two-road settlement frontiers, port availability and already-visible competition. The richer head added a joint one-roll payment estimate under frozen production. It priced the required roads and settlement together, so the same resource card could not fund both. It did not assume that porting, trading or later placement would make the project affordable. The estimate is a feature, not a promise that the eventual position will be unchanged.

The census ran 1,152 exact setup prefixes, all seats and balanced opponent orders, with separate ordinary and strict traders. Fitting used 64 menus from 50 distinct boards and the held audit used 48 menus from 41 other boards. Four fit and eight held shared dice/deck futures produced 1,280 full terminal continuations. The funding-only control takes the alternative only when its hand-and-route proxy is higher.

| Held trading regime | Incumbent | Always alternate | Funding only | Geometry head | Funding-aware head |
|---|---:|---:|---:|---:|---:|
| Ordinary | 85/192 | 75/192 | 84/192 | 80/192 | 82/192 |
| Strict | 60/192 | 56/192 | 58/192 | 59/192 | 60/192 |

The richer head changed nine decisions in each regime. For a diagnostic, choosing and grading the better road on the same half of the held tapes showed +34 wins; grading those choices on the opposite halves showed only +1. This experiment does not establish that outward or port-directed first roads are weaker; it tested the later road, while holding the settlement sites fixed. The audit rebuilt the fit-only heads and held counts. The suite ran 1,276 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_second_setup_funding_rank --output experiments/challengers/365/paired.json
python -m training audit_second_setup_funding_rank experiments/challengers/365/paired.json experiments/challengers/365/audit.json
```
