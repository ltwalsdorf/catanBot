# Challenger 339: Road-first versus Knight-first

Independently repeat the exploratory road direction from Challenger 338, with no inherited outcome labels. On a real post-roll decision where the incumbent chooses a specific paid road and a mature Knight is legal, compare taking that road with playing the Knight. Replan normally thereafter in both cases. No forced second action. Exclude winning or locked sequences. Fit a basic paired ridge ranker on turn, public scores, own hand and road/army margins, and an expanded ranker that adds public features for an immediate road award, rival junctions and potential production recovery and suppression under a legal robber relocation. These production features use the existing discounted production heuristic, not actual cards earned. Neither ranker uses a regime label, opponent private cards, or the result of the relocation.

There were 1,920 complete source trajectories across 120 fit and 120 separate hold boards, all four seats and six opponent orders in each regime. Reserve one decision per source trajectory, then choose 36 fit and 24 held per regime with board and seat coverage before opening outcomes. Fit on four matched randomized futures per menu and freeze before held outcomes. In total the experiment played 960 complete continuation branches over 480 matched futures.

| Arm | Ordinary wins / 96 | Conservative wins / 96 | Ordinary exact road built that turn | Conservative exact road built that turn |
| --- | ---: | ---: | ---: | ---: |
| Incumbent road | 39 | 27 | 96 | 96 |
| Always Knight first | 46 | 27 | 87 | 88 |
| Basic ranker | 44 | 26 | 91 | 89 |
| Expanded ranker | 46 | 25 | 95 | 89 |

The exploratory conservative gain from Ch338 did not replicate. The expanded ranker matched always-Knight on ordinary wins while preserving eight more same-turn placements, but lost two conservative continuations versus either fixed action. Always-Knight more often gained road within the next focal lap (15 vs 14 ordinary, 24 vs 20 conservative), and the eventual winner varied; a gain in award events is not itself a gain in wins. All counts are conditional on sampled decisions, not whole-policy games. No full-game screening or release.

Artifact field `award_road_now_menus` repeats the eligibility flag once per tape, so divide that field by four to count distinct menus. The main win and road-acquisition counts are per tape as labeled above.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_knight_replication --output experiments/challengers/339/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_knight_replication experiments/challengers/339/paired.json --output experiments/challengers/339/audit.json
```
