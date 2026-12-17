# Challenger 309: build now or open a new frontier?

**Archived, not released.** This ranker compares a payable city or settlement with a road that makes a genuinely new site reachable, consumes enough resources to make the original build unaffordable, and leaves a plausible near-term settlement route. The new site's unblocked production cannot be lower than the original site's. The proposal requires one or two missing settlement cards and at least 18% recipe funding probability over four joint rolls on frozen public production and bank availability. This is a screening proxy, not a forecast of trade, robber movement, or actual rival play. Both branches use the real simulator and incumbent continuation with no forced build. Winning proofs are untouched.

36 fit and 36 disjoint holdout boards, paired across six common terminal tapes, all seats and orders, ordinary and conservative traders. 576 source trajectories yielded just 19 qualifying positions: nine fit and ten held. All 19 were settlement versus road, with zero city alternatives. The coverage gate failed.

| Untouched group | Continuations per arm | Incumbent | Always road | Frozen ranker |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 36 | 23 | 22 | 22 |
| Conservative | 24 | 16 | 14 | 17 |

Always road constructed the new site within eight global turns in 13/60 matched continuations versus 3/60 when building first. It cut completion at the original site from 60/60 to 28/60 and early point constructions from 69 to 43. The ranker's two tape halves did not show a repeatable advantage. These are sample-conditional rollouts, not prospective policy win rates. No release screen or live changes.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_frontier_route_rank --output experiments/challengers/309/frontier-route.json
OPENBLAS_NUM_THREADS=1 python -m training audit_frontier_route_rank experiments/challengers/309/frontier-route.json experiments/challengers/309/frontier-route.audit.json
```

Audit reproduced the frozen weights, support counts, balance, and all 228 terminal outcomes as summarized from the raw records. Full suite: 1,097 tests, one skipped.
