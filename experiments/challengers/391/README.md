# Challenger 391: recovery after losing Longest Road

This situational ranker compares the champion's legal action against a paid road that moves the best trail to within one of the award threshold, or the highest champion-scored affordable economic action when the champion already chose that road. It only activates on the first eligible decision within four global turns after a real award loss. It excludes near-win states and winning certificates. The intervention changes one move and resumes natural play. Securing a vacant award still requires an outright lead and at least five roads.

Two board-disjoint panels of 108 boards, four seats, six orders and two negotiating regimes produced 1,728 prefixes or complete source games. Fitting had 27/25 eligible games out of 102/84 games with an observed loss. Untouched coverage was 29/21 out of 99/88. The held audit sampled 24/21 eligible menus. Paired simulations reused the chance seed, with 1,240 completed terminal branches.

Held focal wins (anchor / reclaim / economic pivot / fitted): ordinary 76 / 75 / 75 / 77 of 192; conservative 68 / 64 / 72 / 69 of 168. Reclaim restored the award before the next lap more often than the pivot (96 vs 60 ordinary, 85 vs 44 conservative) but did not beat the pivot in wins. The ranker changed just two decisions per group, below the predefined four-decision floor, and trailed the simpler pivot in conservative games. No full-game screen or release.

`OPENBLAS_NUM_THREADS=1 python -m training train_road_loss_recovery --output experiments/challengers/391/paired.json`
`OPENBLAS_NUM_THREADS=1 python -m training audit_road_loss_recovery experiments/challengers/391/paired.json`
