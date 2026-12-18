# Challenger 331: pay for a point now, or spend to open a point?

**Archived, not released.** We sampled 576 exact incumbent trajectories with balanced seats and rival orders under ordinary and conservative trading. The first design contrasted legal city and settlement builds directly, and also examined one legal bank trade or road that leaves a point affordable on the same turn. The direct city/settlement choice was too rare: ordinary and conservative had 5 and 5 fitting cases and 3 and 4 held cases, below the frozen minimum of 8 per cell. No direct-choice labels were opened.

Before generating any outcomes, we locked a separate bridge-only diagnostic in the supported stratum: 14 positions per regime per fold, using the original unlabeled plan. Every bridge alternative in those menus led to an affordable point under exact public payment on that turn. The ranker selected only the first move; it did not force the simulated follow-on build. Four paired futures per position yielded 368 terminal branches. The compact ranker never intervened. The context ranker changed five ordinary and three conservative choices; the resulting one-intervention continuations won 25/56 vs 28/56 ordinary and 21/56 vs 21/56 conservative. No prospective full-game screen followed.

Reproduce with the same parent revision and job sources:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_dual_point_menu_rank --output experiments/challengers/331/paired.json
python -m training train_immediate_bridge_rank experiments/challengers/331/paired.plan.json.gz --output experiments/challengers/331/bridge.json
python -m training audit_dual_point_menu_rank experiments/challengers/331/paired.json --bridge experiments/challengers/331/bridge.json --output experiments/challengers/331/audit.json
```
