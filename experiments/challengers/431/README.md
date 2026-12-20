# Challenger 431: choose between accepting, declining and the literal counter

Collect actual incoming offers for which the incumbent chose a legal counter and the response menu also permits accepting or declining. Compare the literal counter, immediate acceptance and immediate rejection on identical future draws; never manufacture a richer counter or assume the maker can pay it. Fit an acceptance-over-counter head and a rejection-over-counter head on the very same positions. A joint selector picks the best supported response or keeps the incumbent; single-head and fixed policies are controls. No private opponent cards are features. The terminal result is the label; closure is a diagnostic.

Use exact Robust Evolution 70, Graph Imitation and Frozen Planning under ordinary and conservative negotiation. Before labels, balance seats and rival orders and stratify by the offer maker's public standing and turn band. Freeze both heads on independent fit boards. The held comparison is conditional on a selected menu and cannot establish full-game win rates.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_joint_literal_trade_reply --output experiments/challengers/431/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_joint_literal_trade_reply --input experiments/challengers/431/paired.json --output experiments/challengers/431/audit.json
```

## Results

Each fold generated 384 source trajectories on 48 fresh boards. There were 56 fit and 48 held menus and 2,160 completed branches. The held outcomes below are from 192 matched continuations per trading style, conditional on an actual counteroffer menu.

| Matched tape wins | Natural counter | Always accept | Always decline | Accept-only head | Decline-only head | Joint selector |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 68 | 59 | 69 | 68 | 69 | 68 |
| Conservative | 51 | 47 | 51 | 44 | 52 | 45 |

The joint selector chose to decline zero ordinary menus and only one conservative menu. It tied the acceptance-only head on every ordinary choice and differed on one conservative choice, below the four-menu separation requirement. The conservative selector completed more focal trades (64 versus 8) without improving terminal wins in these forks. No prospective comparison or release; these results do not establish a whole-game win rate. The full suite ran 1,436 tests, one skipped, no failures.
