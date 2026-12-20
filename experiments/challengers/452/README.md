# Challenger 452: Joint funding after a legal economic move

Can a paid action leave a stronger choice between a city, a settlement, and a development card? Given the current public production and bank, enumerate one roll with exact dice weights. Score the best affordable project on each roll, the best point-building project, and whether two distinct projects are jointly affordable without using a resource twice. Each gets full credit if already payable and half credit if one legal maritime exchange suffices. A pair is a funding opportunity, not a prediction that both builds remain legal next turn. No future trades, robber movement, or hidden information are assumed.

At protected midgame menus compare the natural move, incumbent's top legal alternative kind, and a distinct option-funding nominee from the same allowed set. Require the nominee's integer tally to improve by four units over both other moves, without dropping the point-building component by more than four. Preserve immediate point builds and existing certified lines. Ordinary and conservative traders, exact champion/Graph/Frozen lineup, all four seats and six orders. Fit only on board-disjoint terminal continuations, with the same tape for all three actions at each menu. Return to the incumbent after the intervention. These small samples are conditional diagnostics rather than full-game win-rate judgments.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_joint_project_options --output experiments/challengers/452/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_joint_project_options --input experiments/challengers/452/paired.json --output experiments/challengers/452/audit.json
```

## Result

Both styles met coverage quotas. In the fit census, 106 ordinary / 100 conservative games on 58 / 56 boards nominated a distinct option; in the fresh holdout, 92 / 109 games on 59 / 60 boards did. These are counts out of 288 source games and 72 boards per style per fold. Of 407 nominees across both folds, 399 were bank trades; better joint funding for two projects drove a strictly better pair component than both other moves in only 26 menus. There were 32 fit and 24 held menus and 1,152 complete conditional branches.

| Held style | Natural | Fixed score | Fixed options | Fitted score | Edit-matched score | Fitted options |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 48 | 33 | 46 | 44 | 47 | 48 |
| Conservative | 41 | 41 | 42 | 39 | 41 | 42 |

Each row uses 96 matched continuations per policy. The fitted option selector edited one ordinary and four conservative decisions; it tied natural in ordinary and tied its fixed nominee in conservative. No prospective test or release. The audit reproduced four exact triplet menu replays and the full fit; full suite: 1,489 tests, one skipped, no failures.
