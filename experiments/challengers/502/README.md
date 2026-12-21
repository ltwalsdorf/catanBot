# Ch502: Robber exposure in economic action ranking

On the protected natural/score economic menus used in Ch501, compare three
rankers with the same paired terminal labels. The plain ranker has the existing
economic features. The nominal ranker additionally gets alternate-minus-natural
changes in one-roll affordability of a city, settlement, or either, holding the
current public board and robber fixed. The exposure ranker additionally gets
the alternate-minus-natural loss from current odds to the worst case over the
current robber and every productive hex occupied by the focal player. This is
a frozen-resource scenario analysis, not a prediction of opponents moving
the robber. It accounts for the remaining bank stock and publicly occupied
sites, and does not model future spending, trades, discards or theft. No
hidden information or holdout labels enter any feature or fit.

Compare the exposure ranker with the plain and nominal heads at the same held
edit budget, as well as each unconstrained head, the natural action and always
using the alternate. Terminal wins in these one-intervention matched suffixes
are diagnostic, not prospective game win rates. Unlike the earlier
second-settlement analysis, this tests adding resource disruption features on
a broadly reachable set of natural economic menus, not proposing a fixed
opening alternative.

Use two disjoint 48-board bands (52147000, 52149000), all seats, six orders of
exact incumbent / Graph Imitation / Frozen Planning opponents, and both
ordinary and conservative markets. Use 16 fit and 12 held menus per market
with six and eight deterministic matched tapes per menu, respectively.

```sh
python -m training train_robber_exposure_economic_rank --output experiments/challengers/502/paired.json
python -m training train_robber_exposure_economic_rank --output experiments/challengers/502/paired.json --audit
```

## Results

All 48 boards in each market and partition yielded an eligible menu. The
matched panel produced 768 terminal continuations. Held totals per policy
out of 96 conditional tapes per market:

| Market | Natural | Always alternate | Plain | Nominal | Plain at equal edits | Nominal at equal edits | Exposure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 48 | 40 | 48 | 48 | 48 | 48 | 48 |
| Conservative | 24 | 16 | 24 | 24 | 22 | 22 | 22 |

Exposure changed only two of 12 held feature vectors per market. As a
selection rule it chose the same two ordinary menus and one conservative
menu as the equal-budget nominal head. No distinct held contribution from
robber stress and no prospective trial or release.
