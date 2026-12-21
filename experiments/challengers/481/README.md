# Ch481: alternate routes to the same expansion site

For a real incumbent paid road, test another equal-cost edge that leads to a valuable settlement site by two independent future routes, rather than merely a second good settlement site. Enumerate geometrically legal ordered witnesses of at most two further roads; omit sites already frontier-accessible before the first road. Find unavoidable unbuilt edges by intersecting the minimal witnesses for each site. If that intersection is empty, score the site at the worst shortest route remaining after the loss of any one future edge. A site that needs no further roads is unaffected, but it cannot by itself nominate a challenger. Existing roads are never removed. This proxy makes no forecast of rival purchases, future cash, or settlement survival under the distance rule; it accounts only for an unbuilt edge becoming unavailable.

The chosen alternative must improve this score over the natural move without falling below the natural road's best unblocked site, and must pass the existing legal/certified-finish and road-award guards. The simulator continuations force just the first road. Separate fit and held boards use the same incumbent/Graph/Frozen lineups and ordinary/conservative trade protocols. This is a fit diagnostic, not a full-game win rate.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_unbuilt_edge_redundancy --output experiments/challengers/481/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_unbuilt_edge_redundancy --input experiments/challengers/481/paired.json --output experiments/challengers/481/audit.json
```

The fit census covered 66 boards and 528 natural games, 264 per market. No ordinary games and two conservative games (two distinct boards) nominated a different edge, below the predeclared floor of 14 boards per market. In the two examples the unblocked score was unchanged (3 to 3 and 1 to 1) but the robust score rose (1 to 3 and 0 to 1). These are geometric examples, not evidence of more wins. No outcomes, fit, held boards, prospective comparison, or release. The audit reproduced one positive and two negative exact source sequences. Full suite: 1,565 tests, one skip.
