# Ch495: Preserve a growth route from the first settlement

At the actual second settlement decision, test whether choosing a different legal location preserves a settlement site reachable from the first road with one more paid edge. The route must be open given the opponents' actual placements and roads so far. The future site must add at least two pips toward underproduced resources even when measured against the incumbent's settlement pair. The alternative cannot lose more than two production pips overall or reduce the count of covered resources. This is local route legality with a frozen board, not guaranteed funding or survival through the remaining draft.

The first route differs from Ch449/450's shortfall-under-robber objective, Ch484/485's first settlement funding objective, and the second-road policy that starts after both settlements are already selected. This proposal instead asks whether a different second site keeps the actual first route open.

The 84 fitting boards (starting at seed 51447000) yielded 336 second-settlement prefixes in each market, with all four seats and six rival orders. Only two boards in each market supplied a qualified alternate, and they were the same two setups in both markets. The required 14 distinct boards in each market were unavailable. No terminal labels, fit, holdout, prospective validation, or release. The audit replays one qualifying setup in each market.

```sh
python -m training train_second_site_frontier_rank --output experiments/challengers/495/paired.json
python -m training train_second_site_frontier_rank --output experiments/challengers/495/paired.json --audit
```

The funnel was identical in both markets, as expected before any player trades: 11,342 legal alternate placements, 1,421 with a different open route (independent diagnostic), 857 through the production gate, 72 through the subsequent frontier-gain gate, and two through the same-resource-basis guard. The independent route count is not a stage of the production funnel. The final guard rejects a route that only appears more complementary because the initial production mix changed.
