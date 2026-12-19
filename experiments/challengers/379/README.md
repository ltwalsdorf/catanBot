# Challenger 379: exact votes from two published economic policies

This is a coverage check for whether advisor agreement adds signal to a paired outcome ranker. Play naturally with the exact Robust Evolution 70 against the incumbent, Graph Imitation and Frozen Planning, with ordinary and net-card-conservative trading. Winning Offer 55 and Frozen Planning observe the actual focal seat's visible resource history without controlling it. Each reports its exact move on the same legal menu. Agreement means proposing the same alternative, not merely the same kind of action. A solo vote requires the other advisor to choose the exact incumbent move. We record the first eligible cross-family alternative per trajectory. Immediate funded points and certified wins are excluded.

Each panel uses 72 previously unused boards, four focal seats and both regimes. The predefined fitting gate requires at least eight menus per vote type and regime, across at least four boards. The untouched gate needs six per cell across at least three boards. A two-model comparison would train public features with or without vote features on identical paired outcomes, then test both against the incumbent and agreement-only choices. Insufficient coverage cancels rollouts rather than pooling away the missing cell.

| First qualifying proposal | Ordinary fit | Conservative fit | Ordinary held | Conservative held |
|---|---:|---:|---:|---:|
| Both advisors | 9 | 6 | 6 | 6 |
| Winning Offer 55 only | 38 | 29 | 40 | 37 |
| Frozen Planning only | 55 | 43 | 46 | 40 |

Conservative agreement fell two menus short. No outcome simulations or performance claim, no model fit or release. The solo suggestions were more frequent but skewed toward different action directions, so unadjusted advisor comparisons would not isolate advisor information. Road-to-bank accounted for 17 of the 27 consensus menus across the four cells. The independent audit verifies coverage, exact agreement labels and both board panels; all 1,305 tests passed with one skip.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_policy_vote_rank --output experiments/challengers/379/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_policy_vote_rank experiments/challengers/379/paired.json experiments/challengers/379/audit.json
```
