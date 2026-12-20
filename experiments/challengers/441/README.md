# Challenger 441: Do settlement fallback sites survive the next lap?

Restrict the preregistered Ch440 proposer to fallback opportunities, after the earlier outcome-free census found no distinct denial nominations. Keep the public forecast and natural/score/reserve choices unchanged on new boards. Both fitted heads use the same feature shape and ridge regularization; compare against the natural option, fixed options and a score-head control with the same number of edits. Use the four focal seats, six opponent orders, and exact champion/Graph/Frozen rivals in both trade regimes. Select ten fit and eight held menus per regime, at most one per board per regime.

A secondary diagnostic tracks the best reachable site from the post-action set that is still buildable or already claimed by the focal player at the start of their next turn. Include any settlement placed by the tested action. Freeze pip weights at the decision, and omit a triplet from this diagnostic if any arm ends the game before the next focal turn. This measures site retention, not whether the bot won. Terminal labels still use complete continuations; no conditional estimate is a prospective win rate.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_frontier_next_lap --output experiments/challengers/441/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_frontier_next_lap --input experiments/challengers/441/paired.json --output experiments/challengers/441/audit.json
```

## Result

Each fold sampled 132 boards, both styles and all seats (1,056 source games). Twenty fit and sixteen held menus produced 1,056 terminal continuations total. Counts are focal wins on 96 corresponding held tapes per style.

| Held style | Natural | Fixed score | Fixed reserve | Fitted score | Edit-matched score | Fitted reserve |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 49 | 47 | 42 | 50 | 50 | 45 |
| Conservative | 41 | 42 | 45 | 42 | 41 | 42 |

Retaining a producing site at the next focal turn did improve under the forced proposal: ordinary 90/90 matched noncensored trips versus 18/90 natural and 6/90 score; conservative 87/96 versus 12/96 for both natural and score. But the fitted selector made only three edits per style and did not show a consistent conditional win gain. Do not advance to prospective testing or release. Full suite: 1,460 tests, one skipped, no failures.
