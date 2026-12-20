# Challenger 456: Joint production over a full turn cycle

Reuse the broad, protected three-choice economic menus from Ch455: natural plus two different action kinds, balanced across 4–5 and 6–7 points. For each candidate, execute its public economic transaction or construction in the feature calculation, then convolve four rolls through the fixed public payout table. Condition the proxy on no seven, and hold bank stock, robber, ports, roads, and buildings fixed after the first action. This is a planning approximation; subsequent actual play in every terminal label is unmodified.

Compare (1) ordinary public afterstate features, (2) project funding odds with each resource independent but with the exact same marginal receipt distributions, and (3) joint funding odds using the correlated resource vector from each roll. Forecast direct city, settlement and development purchases, either point build, and affordable pairs with no double spend. The second and third heads use the same shape; compare both controls at the joint model's edit count. Board-disjoint fit and held sets, exact champion/Graph/Frozen, four seats and six orders per trading style. Conditional continuations are not a prospective policy win rate.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_menu_lap_funding_rank --output experiments/challengers/456/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_menu_lap_funding_rank --input experiments/challengers/456/paired.json --output experiments/challengers/456/audit.json
```

## Result

Each fold sampled 48 fresh boards. The 32 fitting and 24 held menus yielded 1,152 complete conditional branches. Joint versus independent forecasts differed by at least one probability point for some action and project in 6 of 12 ordinary and 8 of 12 conservative held menus. The two fitted models nevertheless made identical held choices, three ordinary edits and five conservative edits.

| Held style | Natural | Fixed top | Fixed runner | Fitted bare | Bare edit-matched | Independent | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 44 | 43 | 41 | 46 | 42 | 46 | 46 |
| Conservative | 51 | 50 | 57 | 50 | 50 | 50 | 50 |

Each held row has 96 matched continuations per policy. The independent edit-matched control is identical to independent here. No prospective comparison or release. Audit reproduced eight complete triplets and their forecasts plus the complete fit. Full suite: 1,501 tests, one skip, no failures.
