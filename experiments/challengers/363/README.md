# Challenger 363: Compare same-cost settlements that cut rival roads

**Archived for inadequate coverage.** No outcome labels opened, no ranker fitted, no model release. This says how often the comparison arises, not whether cutting a road is worth it.

The outcome-free census replayed 1,920 exact incumbent games across 120 fit and 120 untouched boards, all seats, balanced opponent orders and ordinary and strict trade regimes. It looked for a natural post-roll settlement decision with two distinctly located, already-funded legal choices. One site had to take Longest Road from its rival holder or reduce a rival's trail by at least two when that rival held the award or was close to contention. The other site had to leave all rival trail lengths unchanged. Guaranteed and immediate wins stayed with the incumbent. The simulator's trail and award calculations determined cut eligibility; the features for the proposed ranker use no opponents' hidden cards.

| Fold | Trade regime | Eligible boards | Eligible menus | Award removals | Incumbent already chose cut |
|---|---|---:|---:|---:|---:|
| Fit | Ordinary | 7 | 8 | 3 | 3 |
| Fit | Strict | 8 | 10 | 6 | 8 |
| Held | Ordinary | 11 | 11 | 5 | 9 |
| Held | Strict | 9 | 9 | 2 | 8 |

The predeclared minimum was eight distinct boards in each cell, with at most one retained position per board within a cell. The ordinary fitting cohort had seven. Across all four cells only ten menus offered a cut the incumbent had not already selected, of which three were held. The audit reproduced the independent-board census design and verified that no labels were opened. The suite ran 1,268 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_settlement_road_cut_rank --output experiments/challengers/363/paired.json
python -m training audit_settlement_road_cut_rank experiments/challengers/363/paired.json experiments/challengers/363/audit.json
```
