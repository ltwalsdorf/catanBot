# Challenger 366: Equal-budget opponent diversity

**Archived.** Adding a different opponent family changed some decisions but did not improve held win counts over the equally sized standard-only ranker. No full-game validation or release.

The census replayed 1,440 natural games on three disjoint 60-board panels, rotating all seats and opponent orders with ordinary and strict trading. The focal bot remained Robust Evolution 70. The alternative fitting panel replaced Frozen Planning with Winning Offer 55 from the start, preserving real in-game opponent observations. The standard fitting and held panels retained the exact incumbent, Graph Imitation and Frozen Planning. The paid alternatives were legal road, bank conversion or development purchase actions. Existing exact winning safeguards were preserved.

Each head fitted 48 menus using four paired futures per menu and the same features and regularization. The diverse head replaced half its standard-fit menus with menus from the alternative panel, balanced across trade regimes. The two heads shared 24 standard menus. A single untouched standard-lineup holdout used 40 menus and eight matched futures per menu, for 1,216 terminal continuations across all three source groups.

| Held regime | Incumbent | Always alternate | Standard-only head | Diverse head |
|---|---:|---:|---:|---:|
| Ordinary | 69/160 | 67/160 | 68/160 | 68/160 |
| Strict | 55/160 | 57/160 | 58/160 | 58/160 |

The heads disagreed five times in each held regime. The diverse head's strict gains were all in the second tape half and were equaled by the standard head. This tests changing one training lineup at equal label compute, not opponent diversity in general. The audit rebuilt the board-disjoint plan and both fit-only heads. The suite ran 1,278 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_diverse_lineup_rank --output experiments/challengers/366/paired.json
python -m training audit_diverse_lineup_rank experiments/challengers/366/paired.json experiments/challengers/366/audit.json
```
