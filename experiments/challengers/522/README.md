# Ch522: third fitting shard and frozen wide-corpus nominee

This completes the three fitting shards specified by Ch520 and Ch521 without opening held results. Shard 2 uses 108 fresh board seeds starting 54147000, exact incumbent / Graph Imitation / Frozen Planning in ordinary and conservative markets, all four focal seats and six rotated opponent orders. Each market has 72 selected menus, 12 per natural action family, split 36/36 between early and late score stages. The natural corpus has 864 source games, 144 fit menus, 576 matched tape sets and 1,396 conditional terminal branches (696 ordinary, 700 conservative). Alternative representatives ordinary/conservative: end 56/57; bank 22/20; road 14/16; buy 10/10. Single-shard fitting-only heads change 14/18 ordinary and 12/18 conservative menus at .04, not performance estimates.

Across all three shards (432 fit menus, 1,728 paired tape sets and 4,244 completed terminal branches), run the already committed selection protocol. Each shard is predicted by a model fitted only on the other two, for six predeclared model/margin options. Results from those out-of-fit predictions are conditional on selected menus and therefore are NOT prospective full-game win rates.

| Head | Margin | Ordinary wins / 864 | Conservative wins / 864 | Edits ordinary / conservative |
|---|---:|---:|---:|---:|
| Natural | — | 405 | 346 | 0 / 0 |
| Plain | .025 | 423 | 354 | 54 / 49 |
| Plain | .04 | 421 | 350 | 37 / 28 |
| Plain | .06 | 413 | 352 | 19 / 17 |
| Context | .025 | 418 | 356 | 67 / 60 |
| Context | .04 | 422 | 354 | 50 / 42 |
| Context | .06 | 413 | 349 | 33 / 30 |

The fixed selection rule chooses **context, margin .025**, since it has the highest worst-market pooled gain (10 wins out of 864 matched conditional tapes); ordinary gain 13. By excluded fitting shard, the chosen head's ordinary gains were +4,+3,+6; conservative +12,−4,+2. There is real heterogeneity, and no independent held comparison has yet occurred. The chosen configuration is fitted to all three fitting shards and frozen in `pooled.json` along with source pins and out-of-fit predictions. SHA256 052530ba4ff67482149046eed550f6f4ed2e14a8e4622d3d07fafd9c2a0aaada. No changes permitted after opening untouched held labels. The planned one-intervention overlay remains exactly as previously committed, with legality and certified-finish protections.

Third shard audit (12 exact replays, partition, tape uniqueness, hashes, fit recomputation) and pooled selection exact recomputation passed; 1,671 tests ran, one skip. Next: Ch523 obtains independently held shard 3 (54249000, 8 tapes/menu) then evaluates the frozen model via the already pinned hold script. Both markets must have positive gain, each tape half nonnegative, before measuring full-game prospective win rates on at least 1,008 fresh games per policy per market. No release or production/catalog change in this iteration.
