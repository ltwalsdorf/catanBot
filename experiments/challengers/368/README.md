# Challenger 368: Equally funded road and settlement packages

**Archived for inadequate coverage.** No terminal labels were opened, no ranker was fitted, and no model was released.

The census replayed 1,824 exact incumbent games on 114 fit and 114 held boards with all seats, balanced opponent orders, and ordinary and strict trade regimes. It looked for incumbent paid roads that immediately unlocked a new, already-funded legal settlement. The alternate had to use a different legal road and a different newly unlocked site, for the same total cost. Existing winning certificates and immediate winning paths were not edited. The anchor package used the highest incumbent-scoring settlement available after its chosen road, not a guarantee that the unmodified bot would immediately choose that follow-up.

| Panel | Ordinary boards / menus | Strict boards / menus |
|---|---:|---:|
| Fit | 8 / 8 | 2 / 3 |
| Held | 9 / 9 | 12 / 12 |

The plan needed at least ten distinct boards in every cohort. Three cohorts fell short. Of the 32 menus found, 28 favored the anchor's immediate production gain and four tied; none favored the alternate. That describes availability, not whether one package would win more often. The audit reproduced the plan and confirmed no terminal labels were opened. The suite ran 1,282 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_road_site_package_rank --output experiments/challengers/368/paired.json
python -m training audit_road_site_package_rank experiments/challengers/368/paired.json experiments/challengers/368/audit.json
```
