# Challenger 463: Board-block calibration of a pooled economic ranker

Test whether increasing the previous pooled ranker's edit exposure and calibrating regularization on fitting data only makes it meaningfully more useful. Use the pinned, audited Ch462 reconstruction of only the original fitting partitions from Ch455, 456, 458, 459 and 460. No Ch462 holdout rows participate. Hash each original board seed into one of five folds, keeping all its seats, trade styles and alternatives together. Give each source study equal total weight and each original menu equal weight within its study.

For four ridge penalties, collect out-of-fold scores, choose the top-scoring alternative within each menu, and freeze the nonnegative upper-quartile threshold separately for ordinary and strict markets. Select the penalty by the smaller of its two fitting validation gains (then their sum and stronger regularization for ties). Neither the hyperparameter nor the two score thresholds depend on fresh data. Refit weights once on the complete pinned fitting corpus.

Census 60 fresh boards, both markets and all four focal seats, rotating the six orders of the actual Robust Evolution 70, Graph Imitation and Frozen Planning opponents. Compare the selected policy, always taking the alternative, the incumbent, the fixed .65 ridge with its own fitting thresholds, and the fixed ridge given exactly the selected policy's fresh edit budget. The matched-budget arm uses the cohort only as a descriptive control and is not a deployable policy. These are conditional terminal outcomes from forced moves, not prospective game win rates.

```sh
python -m training train_board_block_economic_rank --output experiments/challengers/463/paired.json
python -m training audit_board_block_economic_rank --report experiments/challengers/463/paired.json --output experiments/challengers/463/paired.audit.json
```

## Results

The 176 original fit menus on 144 boards selected ridge .05. Its out-of-fold terminal differences averaged −.0133 ordinary and −.0114 strict per menu, including unedited menus, so the best predeclared fit choice was itself below the no-edit policy in both groups. Neither those fitted summaries nor the fresh results justify promotion.

The frozen model took 1 ordinary and 2 strict edits across 12 menus each. Natural / always alternate / selected / fixed / equal-edit fixed achieved **50 / 49 / 49 / 49 / 49** ordinary and **21 / 17 / 18 / 20 / 20** strict, out of **96 matched conditional tapes** per arm and market. The calibrated model tied the equal-edit control on exactly the same ordinary menu and disagreed on two strict menus, losing two additional branches. These counts do not measure the policies' prospective full-game win rates. No prospective comparison or release is warranted from this diagnostic.
