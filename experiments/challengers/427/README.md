# Challenger 427: larger test of a public victory-route heuristic

The challenger shifts the incumbent's road and development-card weights toward the nearer of Longest Road and Largest Army when it has 5–8 visible points, nobody has nine yet, and a road or development purchase is legal. The heuristic uses public road lengths, played knights, existing award holders and remaining deck size. A tie leaves priorities unchanged. Existing certificates and offer handling keep the incumbent's behavior. The broader fit exercise did not qualify this profile after the ordinary result was 41 wins versus 40 out of 96. Luke requested a larger test of that exact rule.

This follow-up first reproduces the original ordinary 96-game result, then independently evaluates 252 untouched boards, four focal seats per board, six rotating opponent orders. Both policies play the same exact Robust Evolution 70, Graph Imitation and Frozen Planning rivals. It does not change which rule was chosen or combine the pilot with the new estimate. It is a stronger sample for this lineup, not a deployment screen or a test of every rival mixture.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training validate_award_route_large --output experiments/challengers/427/large-validation.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_award_route_large --input experiments/challengers/427/large-validation.json --output experiments/challengers/427/large-audit.json
```

## Result

The replay reproduced the pilot exactly: 41/96 versus 40/96. The separate 1,008-game panel finished without incomplete games. The challenger won **424/1,008 (42.06%)** versus **426/1,008 (42.26%)** for the incumbent: **−0.20 percentage points** (board-paired 95% confidence interval **−0.68 to +0.28 percentage points**). The new games do not support a gain on this lineup. No model release or site change. The audit matched the checkpoints, recomputed summaries, and independently replayed eight policy-board results across the pilot and validation.
