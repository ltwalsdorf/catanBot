# Challenger 439: Train relative improvements under two trading continuations

At each legal economic fork, compare one incumbent action with the highest-scored cross-family alternative in a fixed score band. Keep guaranteed wins and funded point choices under the incumbent. Replay the actual prefix, preserving observations and memory. From each common position, simulate both moves under each of the two future opponent trading styles, with identical random tapes across moves and styles. Only the rival trade wrapper changes; its underlying policy, earlier observations, and the focal continuation do not. Checkpoints are taken from both source styles and never expose privileged rival data to the features.

Fit the same regularized regression on three targets: mean paired effect over both continuations, paired effect under ordinary traders, and paired effect under conservative traders. The robust selector edits only when both fitted continuation effects clear the margin. Compare it to the natural choice, always choosing the alternative, the fitted mean selector, and the mean selector with the same edit budget. Report all four source-style by continuation-style cells separately on disjoint held boards. These are conditional comparisons, not a candidate's full-game win rate.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_same_state_trader_rank --output experiments/challengers/439/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_same_state_trader_rank --input experiments/challengers/439/paired.json --output experiments/challengers/439/audit.json
```

## Result

Each fold sampled 48 boards, all four seats, both source trading styles (384 source games). Twelve fitting menus and ten held menus per source style, six and ten tapes respectively, yielded 1,376 terminal branches. Counts per cell are focal wins on the same 100 held tapes.

| Prefix | Continuation | Natural | Always alternative | Mean | Matched mean | Robust |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Ordinary | 63 | 62 | 60 | 61 | 61 |
| Ordinary | Conservative | 49 | 53 | 50 | 50 | 50 |
| Conservative | Ordinary | 47 | 39 | 46 | 44 | 45 |
| Conservative | Conservative | 44 | 43 | 44 | 41 | 44 |

The robust head matched or beat the equal-budget mean head but not the natural move across the four cells. It made four edits on ordinary prefixes and two on conservative prefixes. No advancement to prospective testing and no release. Full suite: 1,456 tests, one skip, no failures.
