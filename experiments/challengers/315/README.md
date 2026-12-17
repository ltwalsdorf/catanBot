# Challenger 315: Paid road or maritime trade

**Disposition: archive only; no release.**

Compare a legal midgame road and a payable bank or port trade when the incumbent chooses either family. This does not test setup roads. The outcome-free census requires both directions before labels. Both branches preserve any certified win and continue as the incumbent after their first move.

Train two rankers from identical matched terminal futures. The network ranker adds newly reachable legal settlement sites, potential new port discounts if those sites are settled, longest-trail change, road supply, the bank rate and one-roll funding differences. The ability to reach a port site is distinct from obtaining the discount in play.

Fit and held panels each use 36 disjoint boards, all seats, all six rival orders, and the exact incumbent alongside Graph Imitation and Frozen Planning, with ordinary and trade-resistant groups.

| Direction | Fit ordinary | Fit strict | Held ordinary | Held strict |
|---|---:|---:|---:|---:|
| road>bank | 73 | 74 | 62 | 68 |
| bank>road | 34 | 38 | 27 | 32 |

The audit reproduced 1,344 complete branches. The table shows conditional wins, not whole-game policy win rates.

| Fold | Trading | Paired futures | Incumbent | Always alternate | Compact | Road network |
|---|---|---:|---:|---:|---:|---:|
| fit | ordinary | 192 | 68 | 74 | 80 | 81 |
| fit | strict | 192 | 59 | 52 | 61 | 59 |
| hold | ordinary | 144 | 62 | 65 | 63 | 62 |
| hold | strict | 144 | 62 | 57 | 63 | 63 |

Actual held outcomes by the end of the second following focal turn: settlement / settlement on a road-opened target / a settlement that improves the bank rate.

| Trade regime | First move from incumbent | Futures | Road arm | Bank arm |
|---|---|---:|---|---|
| ordinary | road>bank | 72 | 32 / 20 / 13 | 24 / 13 / 8 |
| ordinary | bank>road | 72 | 32 / 11 / 18 | 54 / 7 / 21 |
| strict | road>bank | 72 | 21 / 3 / 6 | 16 / 3 / 5 |
| strict | bank>road | 72 | 36 / 3 / 20 | 53 / 2 / 27 |

Reproduce from the pinned base with the new training files applied:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_maritime_rank --output experiments/challengers/315/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_maritime_rank experiments/challengers/315/paired.json experiments/challengers/315/audit.json
```
