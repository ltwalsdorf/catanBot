# Challenger 282: move-ranking pilot

This is the first dataset and model under the new training approach, not a release. From each source game, reserve one observed decision and branch each candidate action through eight complete games. The alternatives share the same dice seeds within a position. Collection and fitting use real simulator legality; features are limited to the acting player's observation. Incumbent guaranteed-win proofs never enter the replacement menu. Entire board groups are held out before fitting.

- 192 source games on 48 boards: all four seats, ordinary and conservative traders.
- 141 qualifying positions and 3,064 completed continuations.
- 261 fitting pairs and 85 held pairs. Held mean squared error was 0.05608 versus 0.05479 for the neutral predictor.
- The frozen model proposed no qualifying economic changes on held positions. It proposed one trade change that did not win more continuations. The preliminary gate appropriately refused to run release validation.
- **Coverage gap:** although the menu implements city and settlement, neither appeared in the pilot labels. The selection rule needs separate strata for funded point builds before this data can teach build-vs-buy comparisons. Don't interpret the pilot as a test of all legal moves.

Reproduce the collection on the recorded seed, then fit from the same report:

```sh
python -m training collect_move_rank --output experiments/challengers/282/challenger-282-move-rank-data.json
python -m training fit_move_rank --report experiments/challengers/282/challenger-282-move-rank-data.json --output experiments/challengers/282/challenger-282-move-rank-data.fit.json
```

The collector's recorded checkout immediately predates the preceding archive-only commit. That archive does not modify the simulator, deployed champion, or dependencies used for this dataset.
