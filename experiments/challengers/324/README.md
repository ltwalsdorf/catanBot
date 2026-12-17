# Challenger 324: choosing economic moves when behind

This experiment compares later midgame opportunities where the focal bot trails the strongest visible rival by at least two points with opportunities where it is tied, ahead, or one point behind. The candidate menu is conditional on public standing and known focal inventory rather than a game's eventual loss. It uses unlocked decisions with four to seven focal points, before any rival has nine. When a point build is already the incumbent's choice and funded, the experiment does not replace it with a non-point action.

For each of two fixed proposal objectives (expansion or reserve), the collector directly searches the legal different-family moves and compares the best with the literal incumbent action. If the global winner is same-family but the best cross-family move still clears the objective margin, the collector keeps it rather than dropping the window. An empty first attempt does not foreclose a later unlocked decision that turn. The audit reports those events as unique source-trajectory counts, not terminal opportunities or necessarily useful decisions.

Four fixed strata cross the objective and standing. Scheduling first verifies coverage on disjoint fit and held boards with all seats, six balanced rival orders, ordinary/conservative play, and exact incumbent/Graph Imitation/Frozen Planning opposition. A balanced selected sample retains at most one decision per source trajectory. Each terminal pair shares future tapes, with either the alternate or literal incumbent action, then follows the incumbent thereafter. Compact and standing-aware ridge selectors use the same training outcomes and fixed action margin. Standing-aware features add score gap, production deficit, and how economic afterstate deltas interact with those measures. This diagnostic cannot establish the causal effect of being behind or the win rate of a deployed policy.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_standing_move_rank --output experiments/challengers/324/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_standing_move_rank experiments/challengers/324/paired.json experiments/challengers/324/audit.json
```

## Results

Across 576 trajectories, the fitting census found a cross-family runner-up the old proposer would have skipped in 26 ordinary and 33 conservative games (of 144 each). A later eligible opportunity after an empty first attempt appeared in 78 ordinary and 75 conservative fitting games. Counts overlap; neither observation implies better outcomes. The audit verified 96 fitting menus, 64 held menus, and 1,920 completed terminal continuations.

| Opponents / standing | Incumbent | Always substitute | Compact | Standing-aware |
|---|---:|---:|---:|---:|
| Ordinary / close | 27/96 | 30/96 | 28/96 | 28/96 |
| Ordinary / trailing | 21/96 | 12/96 | 18/96 | 21/96 |
| Conservative / close | 44/96 | 46/96 | 42/96 | 44/96 |
| Conservative / trailing | 10/96 | 9/96 | 11/96 | 11/96 |

A blunt instruction to switch when behind did not help. The standing-aware selector changed only two ordinary and five conservative trailing decisions, below the prescribed floor, and did not improve consistently across paired halves. No prospective screen or release. The full suite ran 1,154 tests with one skip.
