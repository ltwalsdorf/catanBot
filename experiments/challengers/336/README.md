# Challenger 336: Balanced counteroffers

Can a card-neutral two-for-two exchange remain viable against conservative traders without giving up terminal wins? For naturally received one-for-one offers, compare the exact incumbent decision, a one-for-one counter substituting a different payment, and a two-for-two counter that asks for the same substitute plus the original payment and adds one other card we have at least twice. All terms target the same maker. Select the two counter terms from public observations, own hand, and tracked affordability, before any outcomes are opened. This is not a test of charging a net premium.

Use 672 complete incumbent source trajectories, 42 separate boards per fit/hold fold, all focal seats and balanced opponent orders, in ordinary and conservative lineups. Exact incumbent, Graph Imitation and Frozen Planning occupy the other seats. Freeze 96 fit and 72 held menus stratified by actual response, with four matched future random streams each. Fit two ridge rankers on paired differences versus the incumbent: terminal wins only, and terminal wins plus 0.12 times the change in own city/settlement builds by the end of the next own turn minus the maker's immediate same-turn city/settlement builds. These build counts don't attribute funding to a transaction. Rebuild fit weights and audit exact closure separately from initial replies.

Held results (36 distinct menus and 144 continuations per regime and arm):

| Arm | Ordinary wins | Conservative wins | Ordinary exact closures (menus) | Conservative exact closures (menus) |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 61 | 39 | 17 | 12 |
| One-for-one substitution | 54 | 35 | 19 | 15 |
| Balanced two-for-two | 54 | 43 | 20 | 20 |
| Terminal ranker | 57 | 40 | 15 | 12 |
| Build-tempo ranker | 58 | 39 | 14 | 11 |

The balanced control closed more often in both regimes and scored higher than incumbent on the conservative branches, but it lost seven ordinary continuations. The two learned heads differed on 11 of 72 held menus; neither improved both regimes. These are single-intervention continuation counts, not complete playing-policy win rates. No native validation or release. The live model is unchanged.

Reproduce from main at the parent commit:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_balanced_counter_rank --output experiments/challengers/336/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_balanced_counter_rank experiments/challengers/336/paired.json --output experiments/challengers/336/audit.json
```
