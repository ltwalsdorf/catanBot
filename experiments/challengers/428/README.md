# Challenger 428: favor a first setup road toward a port

Luke observed that the bot's first setup road usually points inward and asked whether adding a port preference helps. Freeze Ch275's geometry-only setting at weight +1.5, before looking at any fresh outcomes. The adjustment can change only the first free road, not the original settlement, the second setup-road policy, or how the bot plays once setup is done. A candidate road must shorten the path to an open port site within two additional paid roads, and the improvement has to offset the incumbent's loss in road score. Being near a port is not the same as acquiring or using it.

Test 252 fresh boards in each of two disjoint regimes, all four seats and six rotating rival orders against exact Robust Evolution 70, Graph Imitation and Frozen Planning. In the second panel the rivals decline net-card giveaways. There are 1,008 complete games per policy per panel, with matched starting conditions. Report board-paired intervals and count shorter routes, early paid ports, and uses through global turn 32. Do not use the diagnostics or observed test outcomes to tune this arm. No release without separate gates.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training validate_first_port_road_large --output experiments/challengers/428/port-validation.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_first_port_road_large --input experiments/challengers/428/port-validation.json --output experiments/challengers/428/port-audit.json
```

## Results

| Lineup | Port-first wins | Incumbent wins | Paired gain (95% CI) | Port built by turn 32, port-first vs incumbent |
| --- | ---: | ---: | ---: | ---: |
| Ordinary traders | 420/1,008 | 417/1,008 | +0.30 pp (−1.56 to +2.16) | 259 vs 196 |
| Conservative traders | 349/1,008 | 341/1,008 | +0.79 pp (−1.30 to +2.89) | 233 vs 181 |

The opening-road change achieved its intended effect without moving any first settlement. It led to 492 early ports versus 377 in the matched incumbent runs, and 318 games with an early port trade versus 280. Win-rate intervals include zero in both lineups. No promotion; Robust Evolution 70 remains unchanged.
