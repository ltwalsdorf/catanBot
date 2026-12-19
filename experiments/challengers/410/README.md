# Challenger 410: two maritime exchanges into immediate construction

Test legal city and settlement plans that require **exactly two** bank or port exchanges from an actual first eligible incumbent decision. Both exchanges must reduce the chosen recipe's shortage by exactly one, with exact bank supply and port rates. No production or future trade consent is assumed. Already funded point buildings, locked plans, and visible closeout states stay with the incumbent. When available, the same candidate-selection rule prefers a different first move, then fewer paid cards and greater public post-build production.

The fourth arm commits to both exchanges and the chosen point build. Its three controls are the incumbent move, the first exchange followed by natural replanning, and both exchanges followed by natural replanning. If the candidate's first exchange equals the incumbent's choice, those first two arms must replay identically. A separate ridge head estimates the full plan's paired win lift against each control. The plan is selected only if all heads predict a margin. A common tape shares future chance for every arm; this is a terminal-continuation diagnostic, not a deployable result.

Fit and untouched held folds have 72 maps each, with four seats and six opponent orders. Each contains both ordinary and conservative trading games against exact Robust Evolution 70, Graph Imitation, and Frozen Planning. Each trading regime must produce qualifying cases on at least eight distinct boards before paired labels are bought. At most 16 cases per regime in fit and 12 per regime in held are selected, one per board in each regime.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_two_exchange_point \
  --output experiments/challengers/410/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_two_exchange_point \
  --input experiments/challengers/410/paired.json --output experiments/challengers/410/audit.json
```

## Result

There were 43 ordinary and 46 conservative qualifying fit games (33 and 34 distinct maps), and 43 and 48 held (36 and 34 maps). The 32 fitting menus and 24 held menus yielded 272 paired four-arm continuations, or 1,088 terminal games. Every held menu began the proposed plan with a move different from the natural anchor.

| Held lineup | Anchor | First exchange | Two exchanges | Full build | Learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 36 | 36 | 36 | 38 | 35 |
| Conservative | 36 | 37 | 37 | 39 | 36 |

Counts are wins out of 72 common tapes per lineup; each tape compares all four forced arms. The modest fixed-build gain did not repeat across both tape halves in either lineup. The learned head chose the plan in only one ordinary and no conservative held positions. No full-game screen or release.
