# 474: City placement for funding two complementary purchases

Compare the incumbent's actual paid city placement against a legal
same-cost city that makes at least one pair of purchases more likely to
be jointly affordable. The pairs are city + development card, settlement +
road, city + settlement, and two development cards. This measures funding
from a single hand without counting the same cards twice. Public piece,
site and deck availability gate the relevant recipes. It does not plan or
execute the forecast purchases.

Use the exact 2d6 weights for all four-roll number multisets on a frozen
board, with the currently blocked tile withheld. Compute finite-bank
claims for each number at current supply, then cap cumulative own receipts
at current stock. This is a fixed-board approximation, not a simulation of
future bank transfers, robber moves, spends, trades or discards. The
nominated city must add at least 1.2 percentage points to the modeled
chance of funding any pair, with a capped sacrifice in nominal own
production and incumbent score. Protected same-turn wins are not changed.

Fit a base model from single-recipe probabilities and standard context,
and a second model adding joint-pair probabilities. The held comparison
uses the same edit budget for the base ranker as for the second head.
Prespecify fitting and held boards for each market, with actual incumbent,
Graph Imitation and Frozen Planning rivals and balanced seat/order coverage.
The rollout horizon metric is an additional paid structural point after the
intervened city, not merely the city point itself.

```sh
python -m training train_city_purchase_portfolio --output experiments/challengers/474/paired.json
python -m training audit_city_purchase_portfolio --input experiments/challengers/474/paired.json --output experiments/challengers/474/audit.json
```

## Results

Qualifying ordinary/strict boards were 30/19 in fitting and 35/29 in
holdout, out of 72 boards per fold. The rankers used 28 fitting and 24
held menus at eight paired tapes each, for 832 conditional branches.

| Market | Natural | Always alternate | Base | Equal-edit base | Portfolio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 41 | 42 | 42 | 42 | 42 |
| Strict | 51 | 56 | 51 | 51 | 51 |

Counts are out of 96 matched conditional tapes per market. The alternate
improved the model's funding proxy by an average 9.68 ordinary and 4.49
strict percentage points on held menus. Nevertheless, the extended and
base heads picked the same single edit in each market. The extended head
did not improve the number of observed additional structural points over
the natural policy on the matched observation horizons. The strict
always-alternate count is descriptive only, not a prospective win-rate
result. No advancement or release.

Exact four-menu replay, independently checked fit and tallies; 1,544
tests ran, one skipped.
