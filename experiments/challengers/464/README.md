# Challenger 464: Immediate settlement access from the first paid road

Inspect only the incumbent's first road purchase after setup. This is neither the opening road placement nor a later road race between large networks. Skip protected lines and any action able to create a five-road route. Require enough cards left after paying for the road to be within two resources of a settlement. Compare the natural road with the legal road opening strictly more new, immediately connected settlement sites with at least four unblocked production pips and no rival currently connected to either the site or a neighboring claim. Break ties by best site yield and incumbent score. Rival protection here is only a public board heuristic, not a prediction about rivals' private hands.

Census all four focal seats on 84 fresh boards in both ordinary and strict markets, with six balanced actual Robust Evolution 70 / Graph Imitation / Frozen Planning opponent orders. Use at most one menu per board per market and 12 per market. After choosing the road, leave all other decisions unchanged and play eight matched random continuations per menu. Record whether a newly connected target becomes a legal payable settlement and is actually built, through the end of the next own turn. Report terminal branches and early censoring separately. The study compares choices at selected positions only and cannot establish a prospective full-game advantage.

```sh
python -m training train_first_paid_road_access --output experiments/challengers/464/paired.json
python -m training audit_first_paid_road_access --report experiments/challengers/464/paired.json --output experiments/challengers/464/paired.audit.json
```

## Results

A different safe-site move qualified in **16/336 ordinary** and **8/336 strict** source trajectories. The sampled boards produced 12 ordinary and 7 strict menus. Natural versus safe-site road:

| Market | New target becomes legal | New target built | Terminal wins |
| --- | --- | --- | --- |
| Ordinary, 96 matched tapes | 22 vs 23 | 22 vs 22 | 43 vs 34 |
| Strict, 56 matched tapes | 11 vs 11 | 11 vs 11 | 20 vs 16 |

Every branch reached the next focal turn. The alternative opened more qualifying sites on paper without converting them into more settlements in either market. The terminal outcomes are conditional on these selected decisions, not full-game win rates. No prospective test or release.
