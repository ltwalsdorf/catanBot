# Challenger 403: spending-prefix curriculum

Train a legal-move ranker from incumbent positions alone or a mix of incumbent and altered early-game spending trajectories. Two exploration policies prioritize different purchases, reserve actions and roads on turns 6–23, with at most one changed action per own turn. Protect funded points chosen by the incumbent and its certified wins. Later sample one valid move contrast per trajectory without looking at outcomes. Two matched dice and hidden-state tapes label each contrast with terminal win differences.

The two training sets contain 238 decisions each, matched by board, seat, opponent order, and style. In the mixed set, 122 decisions replace incumbent decisions with explored positions. The two exploration policies changed 604 actions across 255 fitting trajectories. Both models were frozen before collecting the untouched 48-board incumbent-only holdout. The full archive has 3,948 terminal continuations.

| Held style | Decisions | Neutral MSE | Incumbent-only MSE | Mixed MSE | Incumbent-only / mixed win delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 186 | 0.10618 | 0.10535 | 0.10907 | +2 / −4 |
| Conservative | 184 | 0.13859 | 0.14148 | 0.14276 | +2 / −1 |

Win delta refers to paired continuations for selected changes, not an end-to-end win rate. Broader position coverage worsened predictions and the mixed ranker lost wins in both lineups. Neither setting merited a playing-policy screen. No release.

`OPENBLAS_NUM_THREADS=1 python -m training train_spend_prefix_curriculum --output experiments/challengers/403/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_spend_prefix_curriculum experiments/challengers/403/paired.json`
