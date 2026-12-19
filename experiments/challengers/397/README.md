# Challenger 397: free roads to a funded new settlement

This experiment looks at the incumbent's actual Road Building card use, not a hand-picked played card. It compares natural play with complete legal road-then-settlement packages that begin on a different free edge and unlock an exact site not already reachable. A nominal package ranks production/endpoints, while a second proposal also considers contest and port value. The hand already pays for the settlement, and the fork excludes high-score states and queued wins.

The initial census requires two free roads remaining. After insufficient fitting coverage, a separately seeded pre-outcome variant also allows a package using the second free road and then a settlement. Each design used 120 fitting and 120 held boards, all seats/orders and two negotiation styles, 1,920 sources per design. Strict fitting menus ordinary/conservative: 7/5; held: 6/2. Staged fitting: 6/7; held: 7/11. Both missed the predefined 12-per-style floor. No outcome rollouts or win-rate claim.

`OPENBLAS_NUM_THREADS=1 python -m training train_free_road_point_package --output experiments/challengers/397/paired.json`
`OPENBLAS_NUM_THREADS=1 python -m training train_free_road_staged_package --seed 41647400 --output experiments/challengers/397/staged/paired.json`
