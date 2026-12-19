# Challenger 418: warm donor training trajectories

Winning Offer 55 takes the focal seat's opening and early turns in the donor fit panel. At the first own unlocked pre-roll decision at turn 12 or later, restore Robust Evolution 70 on the same actor, preserving actually observed events, private own hand, RNG, and trade memory. The standard-fit and held panels play Robust Evolution 70 throughout. Only turns 16–48 can supply an economic comparison, so Winning Offer 55 never proposes the menu action or plays a terminal continuation. Every opponent panel is the same exact champion, Graph Imitation, and Frozen Planning, with separately conservative traders.

Replay actual paid cross-family choices among road, bank and development-card purchase. Each example records the incumbent proposal and one legal alternative. Exclude winning plans. Sample independent board seeds, rotating seats and orders and balancing available directions greedily within each panel. Panels use different board seeds, so this is an equal-budget dataset comparison, not a matched comparison of source policies on each individual position. Both fitted heads use 48 menus, four matched terminal futures per menu; the warm-donor head replaces 24 standard fit cases with 24 donor fit cases. The 40 held menus on disjoint, entirely champion-origin boards use eight futures each. Labels for all cases use the exact incumbent focal continuation and the same two action branches within each tape.

The diagnostic gate requires six donor-head edits and four head disagreements per trading style, more wins than both the anchor and the standard-fit head, and no loss in either tape half. These are continuation labels, not full-game win rates or release validation. This is distinct from Ch326's different continuation actors, Ch340's single earlier random spend, and Ch366's opponent changes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_warm_donor_rank --output experiments/challengers/418/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_warm_donor_rank experiments/challengers/418/paired.json experiments/challengers/418/audit.json
```

## Result

There were 1,728 natural source games over three disjoint 72-board panels. The frozen sampling yielded 48 standard-fit, 24 donor-fit, and 40 held menus. There were 608 paired futures and 1,216 terminal continuations.

| Held style | Incumbent action | Always alternate | Standard fit | Warm-donor fit |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 88/160 | 101/160 | 97/160 | 92/160 |
| Conservative | 73/160 | 62/160 | 65/160 | 68/160 |

The donor head differed from the standard-fit head six times in each style. It edited four ordinary and six conservative positions. The donor head underperformed the standard-fit head in ordinary trading and the anchor with conservative traders; it did not clear the gate. The results do not establish whether the different training states or ordinary sampling variation explain the head differences. No full-game screen, release, or Pages change. The repo suite ran 1,407 tests with one skip.
