# Challenger 383: relative opponent order in spend-versus-wait decisions

The incumbent's exact choice is paired with waiting or with its top legal road, bank trade or development-card purchase when it chose to wait. We preserve winning queues, immediately funded structure points and moves that change the focal score immediately. We compare identical-size models with identical public rival features: visible score, hand size, development-card count, production, and knights played. One model sees rival rows ranked by visible strength; the other sees them in clockwise turn order. Both see the same focal and paired action features.

The census covered 1,152 trajectories or prefixes on two disjoint 72-board panels with every focal seat and both trader regimes. There were 287 and 285 ordinary/conservative fitting opportunities and 286 each held. We selected 44 fitting and 36 held menus across boards, for 784 complete terminal continuations using matched chance tapes. Models were frozen before held supervision. The first-opportunity capture favored incumbent spending: 33 of the 36 held menus had incumbent spend and alternative wait.

| Held regime | Incumbent | Always alternate | Sorted rivals | Turn-ordered rivals |
|---|---:|---:|---:|---:|
| Ordinary | 38/108 | 47/108 | 42/108 | 40/108 |
| Conservative | 38/108 | 33/108 | 36/108 | 40/108 |

Turn order produced only two edits in ordinary play and seven in conservative play. The conservative result did not repeat against the sorted control under ordinary play. No opponent finished in the first lap of these held continuations, so the diagnostic speaks to board-development pressure, not imminent losses. Unconditionally waiting or spending as the alternate was not consistent across trading styles. No prospective screen or public release. Audit reproduced the sample, fit and held result. There were 1,312 tests, with one skip.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_opponent_order_rank --output experiments/challengers/383/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_opponent_order_rank experiments/challengers/383/paired.json experiments/challengers/383/audit.json
```
