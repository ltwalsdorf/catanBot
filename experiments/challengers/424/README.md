# Challenger 424: wait versus spend, outside the score shortlist

Measure both directions separately: a natural End with a legal economic alternative, and a naturally chosen economic move with a legal End. This does not count theoretical purchases or pending trades. A paid alternative can be a legal road, settlement, city, bank exchange, or development-card purchase. Protect winning certificates and exclude any public score of nine or more. Rank alternatives by the incumbent's existing score; retain the first example in each game for each direction, stage, and gap bucket. “Near” means the best opposite move is no more than seven score points below the anchor; “wide” means even the best was filtered out of Ch423's shortlist. Save the number of opposite actions and action families. Three legal alternatives here do not imply eligibility under Ch417's additional downside or breadth requirements.

Use fresh boards, both standard and conservative trading panels, and exact Robust Evolution 70, Graph Imitation and Frozen Planning rivals. Fit only on wide End-to-spend menus if at least 16 independent boards per style are available. Use 12 new boards per style for the held comparison. The pooled learner sees public features only; the true trading regime is used for sampling and evaluation, not for scoring a move. Match dice, future cards and theft per fork; let exact incumbent take all later decisions. The paired gate requires six edits per regime, two more wins than both always-wait and always-spend, and no losses in either tape half. This is not a release screen.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_wait_shortlist_coverage --output experiments/challengers/424/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_wait_shortlist_coverage --input experiments/challengers/424/paired.json --output experiments/challengers/424/audit.json
```

## Result

Across 108 fit boards and 864 natural trajectories:

| Fit trading regime | End → near spend | End → wide spend | Paid → near End | Paid → wide End |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 298 games / 106 boards | 0 | 432 / 108 | 421 / 108 |
| Conservative | 342 games / 108 boards | 0 | 432 / 108 | 419 / 108 |

Every board with a near End-to-spend example had a retained near End menu with at least three distinct opposite actions. That is not three distinct action families, and does not imply Ch417's downside filter was satisfied. No natural End had even its best legal paid alternative outside the seven-point band within the measured scope. Widening this specific score threshold would not expose new End menus here. Alternative selection *within* those menus remains a separate question. The predeclared gate stopped before generating labels or opening held boards. No model fitted or released. Full suite: 1,424 tests with one skip.
