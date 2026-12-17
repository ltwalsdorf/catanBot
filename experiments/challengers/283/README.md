# Challenger 283: give point builds a place in the training menu

The earlier pilot never sampled a city or settlement. This cohort assigns each source game to a city, settlement, no-point economic decision, or incoming trade before playing it. The runtime and collection menu share the same implementation. Candidate moves are selected within each action family instead of filtering different families by a single heuristic score. Legality and the incumbent's guaranteed wins remain protected.

96 boards, 384 scheduled games, and 321 realized menus. Eight shared dice tapes per move yielded 7,528 completed continuations. The menus included 97 city options and 115 settlement options, compared with zero of either in the first cohort. The funded-city stratum still missed more targets than other strata: 56/96 sampled versus 78/96 settlements, 95/96 no-point decisions, and 92/96 trades.

The same regularized ranker fit 842 paired comparisons and saw 264 on different boards. Its held error was 0.03029, worse than the neutral predictor's 0.02826. It proposed two economic changes, which averaged -12.5 pp terminal win change across their paired tapes, and one incoming trade change which tied. No live candidate or release. The audit breaks down split-tape agreement by stratum, rather than assuming eight continuations resolve each decision reliably.

Collect and fit from the root:
```sh
python -m training collect_move_rank_stratified --output experiments/challengers/283/challenger-283-move-rank-stratified.json
python -m training fit_move_rank --report experiments/challengers/283/challenger-283-move-rank-stratified.json --output experiments/challengers/283/challenger-283-move-rank-stratified.fit.json
```
