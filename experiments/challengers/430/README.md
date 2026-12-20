# Challenger 430: alternatives that retain a legal point this turn

At a naturally chosen non-building decision, compare the literal incumbent, the highest-scored cross-family non-building alternative, and a different score-near alternative that leaves an actual city or settlement affordable and open on the same turn. Here “non-building” excludes direct point construction; a road, card purchase, maritime exchange, or End may qualify. End cannot leave any building option this turn. The score-only alternative must lack the challenger’s point type. Stratify by point type and whether the exact build is newly opened or already legal. Preserve certified wins and skip public scores of nine or higher.

Each policy resumes natural play after the first action, so this measures the value of the proposal, not the benefit of a forced build. Rankers have the same public features, differing only in which proposal supplies the alternative and training target. Use exact champion, Graph Imitation and Frozen Planning as rivals. Matched continuation tapes and disjoint fresh source blocks are fitting diagnostics, not a full-game win-rate test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_same_turn_point_proposal --output experiments/challengers/430/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_same_turn_point_proposal --input experiments/challengers/430/paired.json --output experiments/challengers/430/audit.json
```

## Result

The 84 fresh fitting boards supplied 672 source games. Across them, the collector found only two ordinary and three conservative games with a challenger proposal opening an immediate settlement of a type the score alternative did not fund. There were no qualifying city or retained-point windows in either style. That is below the seven-independent-board quota in every cell. The replay audit separately validated each discovered follow-up as legal in the actual simulator. No continuation labels were opened, no ranker was fitted, and this run does not establish whether the proposal wins more games. Full suite: 1,435 tests run, one skipped, no failures. No changes to the live bot or Pages.
