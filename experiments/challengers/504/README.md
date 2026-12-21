# Ch504: Sustained point-recipe denial with a fixed robber victim

Compare a natural robber move with two nominations that steal from the same
seat. The gross nominee minimizes expected victim production after accounting
for focal production. The bottleneck nominee minimizes the best renewable
city or settlement recipe rate from visible production, using the minimum
expected receipt divided by required cards over a recipe's ingredients. Include
only point recipes with an existing legal place to build and available piece.
The proposal must not block more of the focal player's production, may release
at most three additional gross victim pips, and must be a distinct move with
strictly stronger modeled recipe denial than both other arms. Gross nomination
can equal the natural move. The bank-stock adjustment is based on current
public stock, held fixed. The recipe metric is a frozen-board production proxy
without rival inventory guesses, offers, port conversions, or claims that the
robber remains there. Unlike Ch465 it does not use a recent request; unlike
the earlier same-victim recipe pair, it does not use a hidden-hand posterior or
restrict the victim to the next seat at eight or nine points.

Use disjoint 60-board groups at 52347000 and 52349000, all four focal seats,
six orders of exact Robust Evolution 70 / Graph Imitation / Frozen Planning
and ordinary and conservative trading. Select 14 fit and 12 held nominations
per market from distinct boards, and five and six matched future tapes per
menu respectively. Both heads rank identical literal actions on identical
outcome tapes; the baseline omits only the recipe feature. Compare held
terminal wins against the baseline at the same edit count. These are
conditional continuation diagnostics, not a prospective game win rate.

```sh
python -m training train_robber_sustained_recipe_rank --output experiments/challengers/504/paired.json
python -m training train_robber_sustained_recipe_rank --output experiments/challengers/504/paired.json --audit
```

## Results

Distinct proposal support was 110/240 ordinary and 124/240 conservative
natural games at fit, and 102/240 and 129/240 at hold. The held cases were
distributed across 52 ordinary and 56 conservative boards. The 52 selected
menus yielded 284 matched sets and 852 terminal continuations.

| Held market | Natural | Gross | Bottleneck | Baseline head | Equal-edit baseline | Recipe head |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary (72 sets) | 30 | 29 | 28 | 32 | 32 | 32 |
| Conservative (72 sets) | 26 | 29 | 29 | 26 | 26 | 26 |

The recipe feature produced the same two ordinary and four conservative
held choices as its equal-budget baseline, despite broad nomination
coverage. No prospective test or release.
