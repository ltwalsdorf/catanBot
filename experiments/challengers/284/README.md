# Challenger 284: more replay samples and separate outcome targets

This cohort replays each legal move on 16 matching dice tapes rather than eight. It retains the same stratified menu as 283 and keeps whole boards out of training. The fit uses only training boards from the earlier cohort plus the new training split. It learns terminal win and two-lap score margin separately; the latter is a small, fixed contribution to the final rank.

- 192 source games, 165 realized menus, and 7,824 complete continuations. The menus include 50 city and 63 settlement options.
- 1,281 training pairs, 150 pairs on fresh held boards.
- Terminal-win held MSE: 0.01301 versus 0.01257 for predicting no change. Two-lap margin held MSE: 0.29541 versus 0.38423 for predicting no change.
- No held decision exceeded the fixed action margin. The terminal model did not advance to the champion screen. The browser runtime smoke is a legality and serialization check, not a performance benchmark.

```sh
python -m training collect_move_rank_replicated --output experiments/challengers/284/challenger-284-move-rank-replicated.json
python -m training fit_move_rank_replicated --report experiments/challengers/284/challenger-284-move-rank-replicated.json --older-fit-only experiments/challengers/283/challenger-283-move-rank-stratified.json --output experiments/challengers/284/challenger-284-move-rank-replicated.fit.json
```
