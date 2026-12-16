# Challenger 270: Posterior Monopoly denial

**Decision:** reject: no Monopoly denial profile cleared both fit controls. Exact incumbent: Robust Evolution 70, `classic-knight-preroll-v1`.

A rival's average hand can look unable to build even when some feasible hands already fund a point. This overlay scores how much the best immediate project would suffer if one resource type disappeared. For the matched control it estimates interruption on the expected hand; the treatment averages the same interruption across feasible hands in the live tracker. Point builds weigh 1 and development purchases 0.38. If the rival can still fund an equally valuable build, the denial is zero. Relative action order, public score, and bonus bounds are the same in both variants. This is added only for legal post-roll Monopoly plays before the focal seat reaches nine, leaving inherited card timing rules, scored terminal wins, and certificates intact. No hidden hand is read by the playing policy.

The proxy does not forecast trading, a new roll, alternate resource substitution, or future card gains from saving Monopoly. It only compares funded opportunities before and immediately after a hypothetical resource wipe. Two strengths were fixed before fitting.

## Matched games
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 91, weight-1.5-mean: 92, weight-1.5-posterior: 92, weight-4-mean: 91, weight-4-posterior: 91 |
| fit_strict | 120 | incumbent: 39, weight-1.5-mean: 39, weight-1.5-posterior: 39, weight-4-mean: 39, weight-4-posterior: 39 |

1,680 completed paired-start natural dice games. Four focal seats; six rotations of exact incumbent, Graph Imitation and Frozen Planning. Strict players refuse net-paying trades. To reach the screen, integration needs +0.5 percentage points over the matched average-hand control, +1 point vs incumbent, and the predeclared strict floor.

## Independent audit and native Play
- Ordinary, 72 complete paired trajectories, 0 censored:
  - incumbent: 30 wins, 26 Monopoly plays, 0 evaluated resource options (0 positive bonuses); mean vs integrated prediction MSE 0.00079 vs 0.00169 over 549 cases.
  - weight-1.5-mean: 26 wins, 9 Monopoly plays, 194 evaluated resource options (9 positive bonuses); mean vs integrated prediction MSE 0.00461 vs 0.00598 over 188 cases.
  - weight-1.5-posterior: 27 wins, 10 Monopoly plays, 214 evaluated resource options (31 positive bonuses); mean vs integrated prediction MSE 0.00427 vs 0.00554 over 203 cases.
- Strict, 72 complete paired trajectories, 0 censored:
  - incumbent: 27 wins, 32 Monopoly plays, 0 evaluated resource options (0 positive bonuses); mean vs integrated prediction MSE 0.00000 vs 0.00098 over 642 cases.
  - weight-1.5-mean: 23 wins, 16 Monopoly plays, 319 evaluated resource options (21 positive bonuses); mean vs integrated prediction MSE 0.00000 vs 0.00211 over 331 cases.
  - weight-1.5-posterior: 23 wins, 16 Monopoly plays, 319 evaluated resource options (44 positive bonuses); mean vs integrated prediction MSE 0.00000 vs 0.00211 over 331 cases.

The audit computes square error from the true interruption label, never supplies that label to the policy, and weights eligible state/resource/rival triplets as observed; repeated views are not independent. The MSE contrasts are paired predictions on the same observed trajectory for each row, not forecasts trained or tuned here. Native private Play completed 16 legal games with 186 eligible resource scores and hidden hands intact. Full tests: 1,005 with one skip. No live changes.

- Board SHA-256: `c589cde419458c222e5ccac344ce2820edfda4366aea92ee03db7a6d812d597a`
- Audit SHA-256: `dec7797fb840c906d5445cadde8c30add5d46d66889115a316b5f6952cf6c5cd`
- Native Play SHA-256: `31f4697af2bfc71428690416bff0bac1c5f90bd3818383e7e28ff603ee893d77`
