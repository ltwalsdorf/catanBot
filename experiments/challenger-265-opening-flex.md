# Challenger 265: Value of switching early build plans

**Decision:** reject: no flexible opening profile cleared both fit controls. Incumbent: exact Robust Evolution 70, `classic-knight-preroll-v1`.

## Hypothesis

A return settlement can cover more than one useful path even if it does not maximize the chance of any single project. This compares a hindsight choice among funded recipes with a fixed objective chosen before the rolls. Both arms start with the exact second-settlement grant, use the same joint distribution of natural dice for both settlements, and score four and eight rolls with weights 0.45 and 0.55. The fixed arm can pick the highest-expectation recipe separately for each horizon. The flexible arm observes the hand first, chooses the best funded recipe in that simulated state, and averages. It never observes actual future dice.

Candidate projects are city, development buy, paid road, and the full spend for road plus settlement. The last is valued only with a plausible third-site exit given known geometry and an available free setup road. Project payouts are a hand-readiness proxy, not a continuation: the calculation does not spend during the horizon, forecast robber shifts, scarce bank stock, opposing placements, or trade. The inherited first pick, actual road direction, and post-setup decisions are unchanged. Only the seven strongest return-settlement alternatives within 2.7 inherited score units can change; a 0.035 advantage is needed to switch.

## Matched trials
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 95, weight-4-static: 89, weight-4-flex: 92, weight-9-static: 90, weight-9-flex: 92 |
| fit_strict | 120 | incumbent: 39, weight-4-static: 37, weight-4-flex: 40, weight-9-static: 44, weight-9-flex: 42 |

1,680 complete simulated games across profiles, same natural-dice starting seeds within panel, all four focal seats and six rotations. Exact champion plus Graph Imitation and Frozen Planning in the mixed lineup; strict rivals refuse net-paying accepts, confirmations or counters. The context challenger needs +0.5 points over its fixed counterpart and +1.0 point over the champion in fitting, with the usual strict floor and separate formal gates if reached.

## Disjoint audit and runtime
- Ordinary, 72 complete and 0 censored:
  - incumbent: 26 wins, 0 close menus, 0 changed return picks; first post-setup settlement / city / development buy before turn 16: [20, 11, 48].
  - weight-4-flex: 26 wins, 70 close menus, 7 changed return picks; first post-setup settlement / city / development buy before turn 16: [21, 13, 49].
  - weight-4-static: 25 wins, 70 close menus, 4 changed return picks; first post-setup settlement / city / development buy before turn 16: [20, 14, 47].
- Strict, 72 complete and 0 censored:
  - incumbent: 23 wins, 0 close menus, 0 changed return picks; first post-setup settlement / city / development buy before turn 16: [15, 6, 48].
  - weight-4-flex: 24 wins, 68 close menus, 5 changed return picks; first post-setup settlement / city / development buy before turn 16: [12, 8, 48].
  - weight-4-static: 22 wins, 68 close menus, 4 changed return picks; first post-setup settlement / city / development buy before turn 16: [16, 7, 48].

Opening actions and trajectory timing are descriptive, not a causal analysis of individual positions. Private native Play took 16 games to completion with legal bot moves and hidden rival hands; 16 return menus were scored. Full suite: 989 tests, one skip.

- Boards SHA-256: `864fe82e411658cc66c179ea6d9c11ba77164b7791fc4c5838716653e90015e1`
- Independent trajectories SHA-256: `9f87970d6be101db17ad870003c298db82f6622cad5aa14dd70e5b13abec9e31`
- Native Play SHA-256: `f3f19853a054bde4aaacc14ea3906ecc26d4eb94740369ae39a752c6b5c7368b`
