# Challenger 338: Ordering a Knight and a paid build

On an actual post-roll main decision with both a mature Knight and a legal build, compare the incumbent's chosen Knight or build with the other action. The third arm takes the same alternate first action, then commits to the original action if it is still legal at the next normal decision that turn, after any robber steps and unless incumbent search has locked a certified sequence. All arms replan normally after that. The broader mature-Knight/build menu was specified before outcomes because a simultaneous, near-term road and army race was previously rare; the census independently tags growing roads and both awards within reach. That strict joint tag appeared eight times across fit source decisions and three times across hold source decisions. Just one held sampled menu met the tag, so this run does not resolve that narrower question.

There were 960 incumbent source trajectories, 60 disjoint boards per fold across all four seats and the six opponent orders in ordinary and conservative lineups, and 56 fit and 41 held menus. Sample four matched futures for three branches per menu (1,164 complete branches). Contrast paired terminal wins with a head that also values new Longest Road or Largest Army by the next focal lap. Fit weights before holdout. Measure whether the plan's follow-up actually overrides what the incumbent would do after the same first action.

| Arm | Ordinary wins / 92 | Conservative wins / 72 |
| --- | ---: | ---: |
| Incumbent | 49 | 25 |
| Alternate, then replan | 47 | 36 |
| Same alternate, then commit if legal | 46 | 36 |
| Terminal ranker | 49 | 24 |
| Terminal plus award ranker | 48 | 24 |

The committed sequence executed its second step on all held tapes, but the incumbent would usually do it anyway. There were only six actual follow-up overrides in ordinary play and two in conservative play. The awards ranker forced none and did not improve wins. The conservative alternate result is conditional, not a full-policy win rate, and the ordinary result moved in the opposite direction. An exploratory split of incumbent road → alternate Knight accounted for +8 conservative continuation wins on eight menus and −3 ordinary wins on six menus; these small, observed groups are not independent evidence or a basis for fitting. No native validation or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_knight_build_sequence --output experiments/challengers/338/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_knight_build_sequence experiments/challengers/338/paired.json --output experiments/challengers/338/audit.json
```
