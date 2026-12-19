# Challenger 420: completed rival exchanges as context for own economic moves

At an actual incumbent economic decision, ask whether rivals' recent, public resource receipts improve the ranking of a different legal action family. Use only completed maritime exchanges by a rival and completed trades between two rivals in the prior three table turns. Exclude pending/declined quotes, activity on the current focal turn, trades involving the focal player, and private events. For each rival, count qualifying exchanges and track the net change in each resource due to those exchanges, not its true hand. Roles are ordered by current visible points, then relative seat.

Use the same anchor and score-near alternative for all heads. The alternative generator does not see exchange history. The independent-board plan samples equal quotas within ordinary/conservative trading, completed-exchange/quiet context, and paid-versus-paid/spend-versus-wait families, balancing seat and opponent order. The plain ridge gets public economic and action features; the receipt ridge also gets the 18 receipt features. In a same-capacity control, rotate actual fit vectors within the same negotiation style, context class and move family; score both augmented heads using the real features on fresh held boards. This tests detailed exchange data rather than merely marking an active trading table. Ch350 instead studied broad public trading-style history crossed with future regimes; Ch408 concerned where to send a fixed outgoing quote.

All paired continuations use identical future tapes and exact incumbent focal play after the fork. Exact incumbent, Graph Imitation and Frozen Planning are rivals in both styles; winning certificates and simulation legality are protected. Require the receipt head to differ from both alternatives on at least six menus per style, beat all reference totals by at least two wins, and avoid any win loss in either tape half. This is not a whole-game release test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_completed_exchange_context --output experiments/challengers/420/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_completed_exchange_context --input experiments/challengers/420/paired.json --output experiments/challengers/420/audit.json
```

## Result

90 fit and 90 held boards yielded 720 natural trajectories per split. Sampling produced 64 fit and 48 held menus, with 768 matched tapes and 1,536 terminal continuations.

| Held style | Anchor | Always alternate | Plain | Real receipts | Permuted fit receipts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 87/192 | 69/192 | 82/192 | 81/192 | 79/192 |
| Conservative | 73/192 | 68/192 | 71/192 | 70/192 | 69/192 |

The real-receipts head changed eight ordinary and thirteen conservative menus. It differed from the plain head six and seven times, and from the permuted head ten and six times. It exceeded only the permutation control, not the plain predictor or anchor, so it did not pass the gate. No prospective screen, release, or Pages changes. The full suite ran 1,412 tests with one skip.
