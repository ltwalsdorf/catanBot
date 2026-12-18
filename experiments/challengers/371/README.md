# Challenger 371: same-price recipient coverage for point-funding trades

This outcome-free collection isolates legal directed offers that would newly
fund a city or reachable settlement for the focal player if confirmed. The
anchor is the exact incumbent offer. The alternate changes only recipient:
same payable give and take, equal card counts, different public standing.
Both recipients have enough *total* public cards to make payment possible;
actual resources, willingness and eventual confirmation are unknown.
Early winning queues and high-score positions are excluded. Both softer and
stronger trading environments use the exact released incumbent, Graph
Imitation and Frozen Planning. A menu does not guarantee execution or safety
from a rival's hidden points. Neither offer is changed in the source games.

| Disjoint panel, 384 games each | Offers | Equal directed | Newly funds point | Boards: lower / higher |
| --- | ---: | ---: | ---: | ---: |
| Fit ordinary | 4,549 | 2,670 | 509 | 72 / 74 |
| Fit conservative | 5,045 | 2,674 | 578 | 73 / 78 |
| Held ordinary | 4,492 | 2,845 | 498 | 66 / 68 |
| Held conservative | 5,053 | 2,792 | 560 | 69 / 76 |

1,536 actual trajectories, all four focal seats and six balanced rival orders
per fold; up to one anchor per direction per trajectory. Both directions exceed
the 16/12 distinct-board fit/held floors in each trading regime. No win,
closure, or realized-build outcome labels were collected, no model was
fitted, and this does not establish a performance gain. It supports replaying
a balanced sample from the exact menus with matched stochastic continuations
and examining actual confirmation and win rate separately. The original
unmodified incumbent remains the benchmark and playable champion.

`python -m training census_point_trade_recipient --output experiments/challengers/371/paired.json`  
`python -m training audit_point_trade_recipient experiments/challengers/371/paired.json`
