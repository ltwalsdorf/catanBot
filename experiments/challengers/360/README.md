# Challenger 360: Broader positions or deeper repeats?

**Archived.** Repeating the same positions more often modestly improved conditional choices relative to the broader ranker but did not beat the incumbent in both trading regimes. Neither matched-budget learner advanced.

From 1,344 incumbent source games, the outcome-free design selected 72 fit menus spanning 52 boards and 40 held menus on untouched boards. The breadth arm used four paired futures for 72 fit menus. The depth arm used twelve on a preselected subset of 24 menus on 24 distinct boards, sharing the first four futures with breadth. A third control used only the four-future prefix on those same 24 menus. The two primary arms each used 288 paired futures; the prefix control used 96. In total, 1,600 actual terminal branches completed. The model family, feature set and decision margin were held fixed.

| Held regime | Incumbent | Breadth | Depth | Prefix |
|---|---:|---:|---:|---:|
| Ordinary | 80/160 | 80/160 | 81/160 | 76/160 |
| Strict | 104/160 | 101/160 | 104/160 | 104/160 |

Breadth had lower squared error on held paired effects (0.0361 and 0.0375 versus depth's 0.0400 and 0.0396), while depth chose fewer overrides. The two disagreed on three menus per regime. The tape-half diagnostic's same-half gains of +23 for breadth and +14 for depth became −4 and +1 when each half selected moves scored on the other half. This diagnostic was not used to choose models or tune on hold. The audit verified the shared tape prefixes and equal budgets, reconstructed all heads from fit data, and reproduced held metrics. The suite ran 1,258 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_card_tape_budget --output experiments/challengers/360/paired.json
python -m training audit_card_tape_budget experiments/challengers/360/paired.json experiments/challengers/360/audit.json
```
