# Challenger 377: can any short port route survive?

A road's potential port sites share blockers. The joint version scores the
best surviving short port target and a small backup bonus separately in each
of three public shadow drafts, then averages the resulting road scores. The
geometry control uses the same value without projected blockers. Both guard
against a large loss of nonport options or best-site production. No actual
opponent placements are used to choose the roads.

In 864 setup positions on 216 fresh boards, geometry and joint forecasts
differed on 46 moves (41 with an existing short port option on the original
road). We replayed all 46 with ordinary and conservative traders, and three
paired chance tapes per position. This is a conditional test of disagreements,
not a full-game estimate for the deployed population.

| Result | Incumbent | Geometry | Joint |
|---|---:|---:|---:|
| At least one short new-port route survived, of 46 | 23 | 19 | 38 |
| Ordinary wins, of 138 | 56 | 59 | 63 |
| Conservative-trader wins, of 138 | 53 | 56 | 51 |
| Ordinary early paid port settlements | 7 | 8 | 4 |
| Conservative early paid port settlements | 4 | 4 | 2 |

The joint rule left more physical routes open but built at fewer of those port
targets by simulator turn 24. A paid port settlement is not the same as using
the port in a trade. The paired board intervals versus incumbent included
zero in both panels, and conservative wins fell. No model was released.

The audit reproduced frozen selections and outcome summaries. 1,302 tests ran
with one skip.

`python -m training test_joint_opening_port_portfolio --output experiments/challengers/377/paired.json`  
`python -m training audit_joint_opening_port_portfolio experiments/challengers/377/paired.json`
