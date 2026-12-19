# Challenger 398: whole-game opening economy router

Choose a city reserve, settlement expansion, or incumbent economy from the opening resource portfolio. The alternatives use the same legal action menu and target the chosen project only on early turns, permitting at most one override per own turn. Neither replaces an immediately payable point, winning certificate, open trade, or development-card play. All arms start with the same draft and dice tape. Fit a regularized conditional portfolio selector from paired full-game win differences, not from project completion proxies. Compare it with the incumbent, each fixed alternative, and a constant arm chosen on fitting data.

48 fitting and 72 disjoint held boards, six opponent orders, four seats and both negotiation styles: 2,880 completed games across all three full policies. Opening assignments and actual overrides were distinct; the router changed at least one move in 54 ordinary and 44 conservative held games. Held anchor / city / settlement / router wins: ordinary 107 / 98 / 103 / 107 of 288, conservative 105 / 97 / 95 / 107 of 288. The constant fitting control was the incumbent. The router avoided much of the loss from the fixed alternatives but tied the incumbent ordinarily and gained only two wins against stricter traders, below the 1.5-point gate. No broader screen or release.

`OPENBLAS_NUM_THREADS=1 python -m training train_opening_economy_router --output experiments/challengers/398/paired.json`
`OPENBLAS_NUM_THREADS=1 python -m training audit_opening_economy_router experiments/challengers/398/paired.json`
