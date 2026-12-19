# Challenger 401: independent replication of the road router

Load Ch400's frozen weights and run the exact original strategies on 108 new boards, with four seats and six opponent orders against both trading styles. No refitting or retuning. All three arms replay from the same match conditions, with 2,592 completed games and 64 group-preserving shuffled controls. Replication required exceeding every comparator by 1.5 percentage points in each style and a positive pooled board-bootstrap lower bound.

| Fresh panel | Incumbent | Fixed port | Fixed production | Frozen router | Shuffled mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, 432 games | 171 | 166 | 179 | 173 | 175.73 |
| Conservative, 432 games | 145 | 138 | 150 | 146 | 144.61 |

The frozen router changed moves in 188 ordinary and 198 conservative matches. Its pooled lift was +0.35 percentage points (95% paired board-bootstrap interval −1.85 to +2.55), smaller than Ch400's +1.39 points in each style, and it lost to the simpler production arm in both new lineups. The fixed port arm gained useful new ports more often (39 and 30 games, versus 26 and 24 for the incumbent) but won fewer games. The fixed production arm was not consistently ahead of the incumbent across Ch400's holdout and this replication, so its one-panel lead is not a release result. No release.

`OPENBLAS_NUM_THREADS=1 python -m training audit_frozen_road_router --output experiments/challengers/401/replication.json`
