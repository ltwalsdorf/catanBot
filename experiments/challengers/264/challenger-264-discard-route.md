# Challenger 264: Feasible compound recipes on seven

**Decision:** reject: no graph-feasible discard profile cleared both fit controls. Exact incumbent: Robust Evolution 70, ruleset `classic-knight-preroll-v1`.

The usual discard score can preserve a recipe for a city or development buy but miss a viable **paid road then settlement**. This overlay values affordable multi-action budgets, including city plus settlement and two cities where existing pieces allow. The matched control values a nominal one-road settlement when no current site is open. The geometric arm requires a legal reachable vertex within one or two new edges and enough pieces. It prices the whole recipe without reusing cards across steps. Neither arm changes the board or plays the route until the later normal turn policy actually chooses to act.

An alternate must stay within 0.65 of the reference single-project score, and beat the incumbent discard by a margin after reranking no more than 12 alternatives. The bounded maritime shortcut requires enough surplus cards, a visible rate and stock. When other seats still act before ours, the compound score combines current readiness and exact one-roll production claims on the frozen board, with a seven yielding no cards. The proxy does not simulate future steals, robber relocations or bank rebalancing; trade availability after hypothetical payouts uses frozen post-discard stock. The overlay leaves hands above 20 cards, visible score nine or more, and inherited finish proofs alone.

## Fitting and validation
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 88, weight-1-nominal: 88, weight-1-route: 89, weight-2.5-nominal: 89, weight-2.5-route: 90 |
| fit_strict | 120 | incumbent: 40, weight-1-nominal: 40, weight-1-route: 42, weight-2.5-nominal: 40, weight-2.5-route: 40 |

1,680 complete paired-policy games, normal dice, four focal seats and all six opponent orders. Mixed rivals are the exact champion, Graph Imitation and Frozen Planning. The strict version bars net-paying accepts, confirmations or counters. The geometric variant needs at least +0.5 percentage points over its matched nominal arm and +1.0 point over the champion to reach the independent screen; it must also clear the strict floor. No held results are used to adjust weights.

## Independent audit and runtime
- Ordinary 72 complete, 0 censored:
  - incumbent: 28 wins, 0 supported discard states, 0 changed discards, 291 settlements including setup.
  - weight-2.5-nominal: 26 wins, 67 supported discard states, 31 changed discards, 291 settlements including setup.
  - weight-2.5-route: 27 wins, 64 supported discard states, 32 changed discards, 292 settlements including setup.
- Strict 72 complete, 0 censored:
  - incumbent: 28 wins, 0 supported discard states, 0 changed discards, 276 settlements including setup.
  - weight-2.5-nominal: 31 wins, 78 supported discard states, 46 changed discards, 276 settlements including setup.
  - weight-2.5-route: 31 wins, 72 supported discard states, 42 changed discards, 277 settlements including setup.

Trajectory totals are descriptive, not a causal claim about the selected discard. The private staged model completed 16 native Play games with legal choices and opponent hand privacy (15 supported menus for the candidate). Full suite: 986 tests, one skip. No live runtime patch is implied.

- Matched board log SHA-256: `3cbd517dc313d1ed88be0397217a85022229fa340b2b2e948fbb778d33469f27`
- Trajectory audit SHA-256: `4de201897cc994e710b5d667a4be29a9742ac40a7d733afdc31d480084a4b282`
- Native Play log SHA-256: `2f25fc6ae5ece6410f70745e1ff6ad903d92090d3d6d6bff77fc10633d3199dd`
