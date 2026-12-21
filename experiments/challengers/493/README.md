# Ch493: Follow-on legal menu coverage

This census asks whether the first protected economic decision changes the distribution of a later legal choice. It is not a win-rate comparison. No model was fitted or released.

- 84 boards per fold, with four focal seats, all six rival orders rotated by board, and both trading lineups. The rivals are the exact published incumbent, Graph Imitation, and Frozen Planning. The fit and coverage-holdout seeds are 51247000 and 51249000.
- The incumbent prefix ends at its first exposed `road>end`, `bank>end`, or `end>bank` menu. The highest ranked legal alternate is compared with the natural action. Menus with an immediately legal city or settlement, or a protected winning line, are excluded.
- Both branches start from the same prefix and share one fresh dice, development-card and theft random stream. After the forced first action, the incumbent resumes play on each branch. It records the first eligible economic menu during the next two focal turns only. A game that ends first is recorded separately.
- Each arm needs at least 16 distinct boards for the same first-to-second direction, counting only prefixes that produced a later menu in both arms. Support in each arm does not mean the two menus in a given pair share the same direction.

Across 1,344 source trajectories, 1,319 supported first prefixes yielded 2,638 short continuations. On the 84 coverage-holdout boards in each market, ordinary trading had a later menu on 207/327 natural branches and 273/327 alternate branches; conservative trading had one on 195/329 and 268/329. A later menu appeared in both branches on 184 ordinary and 171 conservative pairs. The later `road>end` menu was more common after the alternate (71→134 ordinary, 64→139 conservative). This measures exposure, not value.

The `bank>end`→`bank>end` and `road>end`→`road>end` transitions cleared the support floor in both markets and folds. A next stage can fit on conditional terminal outcomes from genuinely different later legal actions, with fresh disjoint held boards. Favorable continuation labels are not evidence of a full-game win-rate improvement.

```sh
python -m training train_second_menu_support --output experiments/challengers/493/paired.json
python -m training train_second_menu_support --output experiments/challengers/493/paired.json --audit
```
