# Challenger 400: paid-road target commitment

On the first eligible paid-road decision, compare the incumbent's edge with legal edges that get closer to a specified port or productive settlement site. Preserve the road award outcome, action family, funded points and winning certificates. For the remainder of the trigger turn and the next own turn, an arm can redirect further roads toward its selected target, but cannot spend on a road the incumbent would not have built. Track settlement at that site and port upgrades within 12 global turns of the trigger.

Fit a conditional selector on 48 boards and evaluate on 72 disjoint boards. All four seats and six opponent orders appear against both trading styles; 2,880 paired games share dice and a prefix. Shuffle held assignments within seat, order and opponent style to control for selection frequency. The best unconditional arm on the fitting boards was the incumbent.

| Held games | Incumbent | Port | Production | Selector | Shuffled mean | Shuffled 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary, 288 | 121 | 121 | 119 | 125 | 120.28 | 127 |
| Conservative, 288 | 84 | 87 | 89 | 88 | 84.33 | 90 |

The learned selector edited roads in 150 and 127 held games. It gained four wins (+1.39 percentage points) against each incumbent lineup, but did not clear the 1.5-point preliminary gate, beat the best conservative fixed arm, or beat the 95th percentile of shuffled assignments. Paired board-bootstrap 95% intervals were −2.78 to +5.56 points and −3.13 to +5.56 points, respectively. The fixed port arm did reach useful new ports more often (36/24 games vs 27/21), but the learned selector did not (27/20). No release.

`OPENBLAS_NUM_THREADS=1 python -m training train_road_goal_commitment --output experiments/challengers/400/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_road_goal_commitment experiments/challengers/400/paired.json`
