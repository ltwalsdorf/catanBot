# Challenger 342: What to receive at a port with a fixed payment

Start from an actual incumbent 2:1 or 3:1 port trade. Keep its offered resource and number paid fixed while changing the resource received. Two generators rank the exact legal receipts by the same weighted project objective (city, settlement, road and development card). The first multiplies separate per-resource probabilities of meeting the recipe; the second counts the joint successes directly. Both forecasts use the same two ordinary rolls and finite bank balances, with the board and robber placement frozen and no player moves in between. A seven produces no resources in this proxy. This is a conditional resource forecast, not an exact next-turn game forecast. Actual branches use the full simulator, and the incumbent resumes after the initial trade.

A 90-board-per-fold outcome-free pilot found 10 ordinary and 7 conservative fit menus, below the preregistered eight-per-cell minimum. We expanded to 156 boards per fold before generating any labels, without changing the decision or threshold. Across 2,496 exact incumbent source trajectories on disjoint fit/hold boards with all seats and orders, the generators disagreed in 30 selected fit menus and 37 held menus. Fit the compact terminal ranker before opening holdout. Four matched futures per menu produced 596 distinct literal action continuations on 268 paired streams. When a generator chose the incumbent's exact receipt, we reused the identical branch.

| Arm | Ordinary wins / 68 | Conservative wins / 80 | Ordinary direct points built by next turn | Conservative direct points built by next turn |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 32 | 44 | 14 | 37 |
| Independent resource marginals | 31 | 42 | 17 | 24 |
| Joint forecast | 29 | 42 | 20 | 28 |
| Learned ranker | 32 | 45 | 17 | 38 |

The joint forecast produced more near-term direct points than the incumbent in ordinary continuations, but fewer wins. The learned comparison changed 1 of 17 ordinary and 3 of 20 conservative held menus (minimum four each) and did not clear the diagnostic. Results are conditional single-action continuations, not complete-policy win rates. No native screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_port_receipt_joint_rank --boards 156 --output experiments/challengers/342/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_port_receipt_joint_rank experiments/challengers/342/paired.json --output experiments/challengers/342/audit.json
```
