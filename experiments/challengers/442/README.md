# Challenger 442: A finish-clock learning signal

Test whether explicitly rewarding quicker wins and penalizing quicker losses helps learn which legal economic choice to take. Compare two identically regularized heads using the same features and the same paired branches. The control learns the difference in terminal binary wins. The experimental head learns the difference in `win + .20 * (2*win-1) / (1 + elapsed_turns / 16)`. Winning is always more valuable than losing regardless of elapsed turns. Only terminal wins, not the shaped metric, can advance the candidate. Also compare to the same edit budget from the binary head, the literal natural move, and always applying the alternate.

Collect on fresh, disjoint boards against an actual Robust Evolution 70, Graph Imitation and Frozen Planning; rotate all four focal seats and all six rival orders with ordinary and conservative trade behavior. Use the unchanged Ch439 natural/score cross-family menu, protected against edits to certified and already-funded point choices. One menu per board per regime. Complete each branch after one legal intervention using the incumbent and identical future tapes. This is a conditional diagnostic, not a prospective win-rate comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_terminal_clock_rank --output experiments/challengers/442/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_terminal_clock_rank --input experiments/challengers/442/paired.json --output experiments/challengers/442/audit.json
```

## Result

Each fold sampled 48 boards and 384 natural games. The 32 fitting menus and 24 held menus produced 1,088 terminal branches. Held ordinary natural / always alternate / binary head / equal-edit binary head / clock head: **54/58/56/56/56** wins from 144 corresponding tapes. Conservative: **46/51/51/51/51** wins from 144. The two fits made identical choices (nine ordinary edits and seven conservative), so the finish-clock target did not change behavior on these fresh menus. No prospective win-rate comparison or release. Full suite: 1,462 tests, one skip, no failures.
