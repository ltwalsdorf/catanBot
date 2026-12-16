# Challenger 267: Settlement pieces and connected sites

**Decision:** reject: champion screen. Incumbent: exact Robust Evolution 70, `classic-knight-preroll-v1`.

## Policy
A city returns a settlement piece, but that extra piece only helps if it can be put somewhere. This intervention scores the change in potential after a paid road, city upgrade or settlement. The stock-only control values spare pieces without graph context. The linked challenger distinguishes a currently connected distance-legal site from one requiring a legal paid connecting edge. Opponent settlements stop a connection and unavailable road pieces stop one-edge projections. Near options are discounted, unique, capped, and reduced when settlement pieces are unavailable. The calculation is a bounded potential, not a claim that adjacent potential sites can all be claimed.

Variants rerank legal already-funded options within two inherited score units. Roads are reranked only against roads, and existing point choices only against other points. Road branches and city/replacement settlement choices are compared after applying the candidate to the board and counting current piece availability. Scores downweight a new project if the post-payment hand is far from a settlement. Setup, offers, development cards, and certified winning actions are unchanged. A nonterminal award or expensive trade opportunity is not independently modeled. Two strengths were fixed before fitting.

## Fit and gate results
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| conservative | 144 | incumbent: 49, candidate: 49 |
| fit | 216 | incumbent: 86, weight-1.1-stock: 86, weight-1.1-linked: 85, weight-2.7-stock: 86, weight-2.7-linked: 89 |
| fit_strict | 120 | incumbent: 37, weight-1.1-stock: 31, weight-1.1-linked: 33, weight-2.7-stock: 31, weight-2.7-linked: 34 |
| screen | 432 | incumbent: 181, candidate: 175 |

2,832 completed games on paired natural starting seeds. Four focal seats and six mixed orders with exact incumbent, Graph Imitation and Frozen Planning. Strict variants do not pay a net card in acceptance, counter or confirmation. The linked proposal needs +0.5 percentage points over its stock-only counterpart and +1.0 point over the champion during fitting, with a strict floor and separate post-fit gates.

## Independent audit and runtime
- Ordinary, 72 finished matched trajectories and 0 censored:
  - incumbent: 28 wins, 0 eligible menus, 0 changed builds, 565 road placements and 290 settlements (both include setup), 107 cities.
  - weight-2.7-linked: 28 wins, 382 eligible menus, 53 changed builds, 568 road placements and 298 settlements (both include setup), 103 cities.
  - weight-2.7-stock: 29 wins, 379 eligible menus, 28 changed builds, 571 road placements and 294 settlements (both include setup), 107 cities.
- Strict, 72 finished matched trajectories and 0 censored:
  - incumbent: 26 wins, 0 eligible menus, 0 changed builds, 593 road placements and 297 settlements (both include setup), 103 cities.
  - weight-2.7-linked: 29 wins, 385 eligible menus, 54 changed builds, 581 road placements and 303 settlements (both include setup), 99 cities.
  - weight-2.7-stock: 24 wins, 383 eligible menus, 36 changed builds, 580 road placements and 298 settlements (both include setup), 103 cities.

These totals summarize natural trajectories, not identical-position causal comparisons. Native Play test: 16 legal full games and 91 eligible menus, opponent hand privacy retained. Tests: 995, one skip. No production site changes are implied.

- Board trace SHA-256: `ba60c1513dfedfcc1e1c747656d4885facb2eb7cabe995e7a58eb5fde090843c`
- Audit SHA-256: `01feb610e57edc0b66d9eee1c1cb14d979736a9ea4f9cc8481de4c7d587da7c7`
- Native Play SHA-256: `bd7dbcb262afbc3e1e9236c068da618178c6b28412847df70ff7dd37d83301cb`
