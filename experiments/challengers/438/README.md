# Challenger 438: Bank-or-wait funding nominations

Ch437's outcome-free census found enough independently sampled liquidity moves but too few investment moves. This follow-up restricts the new proposer to bank trades and waiting. It uses Ch437's unchanged public-information two-roll funding forecast. The comparator is the incumbent's top legal alternative of a different action kind; protected moves are unchanged. Actual simulation continuations still use the incumbent after the one edited move.

Each fold uses 72 entirely new boards, across all four seats and balanced orders of Robust Evolution 70, Graph Imitation and Frozen Planning in ordinary and conservative trade regimes. Select 24 fitting and 18 held menus per regime with at most one per board per regime. Fit on the same paired terminal outcomes; the ablation omits only the four funding-odds differences, so it tests whether the odds aid acceptance of the same nominee. Compare the funded head to both the score and stripped heads at matched edit counts. Results are conditional rollout diagnostics, not prospective full-game win rates.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_joint_receipt_liquidity --output experiments/challengers/438/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_joint_receipt_liquidity --input experiments/challengers/438/paired.json --output experiments/challengers/438/audit.json
```

## Result

Each fold supplied 576 actual source trajectories. Both regimes met quota; 48 fitting and 36 held menus produced 2,448 complete conditional branches total. The table shows focal wins on 216 matched held tapes per regime.

| Held regime | Natural | Always score | Always funding | Fitted score | Edit-matched score | Fitted funding | Odds omitted | Odds omitted, edit-matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 121 | 112 | 105 | 118 | 119 | 114 | 116 | 116 |
| Conservative | 82 | 88 | 89 | 82 | 81 | 89 | 86 | 86 |

The funding head made six ordinary and five conservative edits. The conservative conditional improvement did not carry into ordinary games, and always applying the conservative nominee matched the fitted head. No prospective test or release. Full suite: 1,454 tests, one skipped, no failures.
