# Challenger 314: Build now or make a maritime trade

**Disposition: archive only; no release.**

Compare a legal, affordable city or settlement with the incumbent’s highest-scored payable bank or port trade. Do not require the trade to preserve the original recipe. Both comparisons are fixed before the census. Preserve certified wins and replay the same legal actions and features before each intervention.

The census uses 36 fit boards and 36 disjoint held boards with all seats, balanced orders, the exact released champion as a rival, and two trading regimes. Both action directions must meet support before terminal outcomes are collected. The compact and maritime rankers use the same paired terminal labels; the latter also sees exact trade rate, recipe preservation, resource-specific production and bank stock, and post-payment funding under one frozen non-seven roll. No projected private rival hand or future trade is assumed.

| Direction | Fit ordinary | Fit strict | Held ordinary | Held strict |
|---|---:|---:|---:|---:|
| city>bank | 73 | 68 | 70 | 68 |
| settlement>bank | 50 | 48 | 62 | 50 |

The audit reproduced 1,344 terminal branches. These are conditional results at sampled decisions, not whole-game policy win rates.

| Fold | Trading | Paired futures | Build | Always convert | Compact | Maritime |
|---|---|---:|---:|---:|---:|---:|
| fit | ordinary | 192 | 103 | 96 | 106 | 107 |
| fit | strict | 192 | 79 | 62 | 82 | 81 |
| hold | ordinary | 144 | 72 | 57 | 72 | 69 |
| hold | strict | 144 | 54 | 43 | 52 | 50 |

In the held maritime branch, the counts below show whether the original site and build type were completed by the end of the next focal turn. Completion is not assumed from preserved resources.

| Trading | Recipe preserved | Labeled positions | Futures | Original same turn | Original by next focal turn |
|---|---|---:|---:|---:|---:|
| ordinary | 0 | 12 | 72 | 6 | 26 |
| ordinary | 1 | 12 | 72 | 72 | 72 |
| strict | 0 | 18 | 108 | 12 | 36 |
| strict | 1 | 6 | 36 | 36 | 36 |

Reproduce from the pinned base with the new training files applied:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_point_maritime_rank --output experiments/challengers/314/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_point_maritime_rank experiments/challengers/314/paired.json experiments/challengers/314/audit.json
```
