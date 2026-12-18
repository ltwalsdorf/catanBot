# Challenger 341: Road proposals for one strong site or two options

On real main-turn decisions where the incumbent builds a paid road, compare its exact edge with two independently generated proposals at the same immediate wood and brick cost. The first chooses the best newly reachable settlement site, using visible production, variety, length of the remaining route and current rival site access. The second prioritizes the second-best site as insurance against losing the first, with a small tie preference for the best. A prospective site needs at most one additional legal road, not necessarily funded. It is a geometric option, not a guarantee that the bot can or will settle there. Only menus with three distinct legal edges are eligible; guaranteed sequences remain with the incumbent.

Collect 1,056 complete source games over 66 fit and 66 separate hold boards, all four seats and six opponent orders in ordinary and conservative lineups. Select 36 fit and 24 held decisions per regime. Use four matched future random streams and replan as the incumbent after each edge, for 1,440 continuations. Fit a compact ridge ranker on paired terminal differences, then freeze it before labeling holdout. The two halves use different future draws but share starting boards.

| Arm | Ordinary wins / 96 | Conservative wins / 96 | Ordinary listed sites settled by next own turn | Conservative listed sites settled by next own turn |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 45 | 29 | 7 | 5 |
| Best single site | 46 | 24 | 3 | 8 |
| Two-site portfolio | 44 | 30 | 1 | 5 |
| Learned ranker | 46 | 30 | 7 | 5 |

Neither new generator beat the incumbent across both regimes. The learned ranker chose the single-site proposal exactly once per regime and won one extra continuation per panel; it never chose the portfolio proposal. This did not clear the predeclared floor of four changed menus per regime and superiority over fixed proposals. These are conditional one-move continuation results, not native win rates. No native screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_portfolio_proposals --output experiments/challengers/341/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_portfolio_proposals experiments/challengers/341/paired.json --output experiments/challengers/341/audit.json
```
