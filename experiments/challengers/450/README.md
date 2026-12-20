# Ch450: Where opening funding proposals disagree

Follow up on Ch449's support limit without forcing three distinct sites. At the same second settlement, keep cases where nominal two-roll funding and the worst-one-hex-stressed proxy select different legal sites and the stressed funding gap exceeds 0.015 expected cards. Either proposal can be the natural site. Simulate each unique site exactly once per tape and trading tail. Freeze the first settlement and road, then let the unmodified incumbent choose the next road and later moves.

Natural setup is shared across trader styles. Count a board only once for menu support. Pair the two post-setup trading tails on the same dice and future events. Give each fitted menu equal weight regardless of whether it contains two or three unique actions. Compare nominal-feature ridge, stressed-feature ridge, the nominal-feature model at the same edit budget, and the three fixed choices. Small conditional estimates do not measure prospective full-game win rates.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_setup_resilience_pairs --output experiments/challengers/450/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_setup_resilience_pairs --input experiments/challengers/450/paired.json --output experiments/challengers/450/audit.json
```

## Result

The fitting census found 30 qualifying prefixes on 23 of 120 independent boards (18 two-site and 12 three-site menus). The fitting sample used 22 boards, crossed into the two trader styles with six common tapes per board. The full and equal-edit nominal-feature rankers chose the same sites on all fitting menus in both tails.

The fresh holdout had 20 qualifying prefixes on 16 of 120 independent boards (10 two-site and 10 three-site menus), below the predefined minimum of 18 boards. The run stopped before collecting held outcomes. Fit totals alone do not justify a whole-game comparison or release.
