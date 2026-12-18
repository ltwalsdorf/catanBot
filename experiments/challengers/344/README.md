# Challenger 344: Does following through next turn change the value of a road?

Compare the incumbent's exact paid road and a different legal road pointing to a different settlement site. Both roads cost one wood and one brick, and their nominated projects need the same number of additional roads (zero or one). Each first road is tested under both ordinary replanning and the same bounded follow-through policy. In the latter, at the start of the next own main phase, settle at the nominated site if legal and payable; add the exact planned intermediate road only if both recipes are already funded and the path still works. No forced trade, no saving action before that window, no overriding a certified finish, and no commitment after that turn.

There were 1,536 complete source games over 96 fit and 96 disjoint held boards, all focal seats and six opponent orders, ordinary and conservative lineups. Freeze 64 fit and 48 held menus and run four matched futures per menu with four arms each, totaling 1,792 complete branches. Compare identically parameterized ridge rankers trained separately on the first-road difference with and without follow-through. The held results are single-menu continuations, not policy-level game win rates.

| First action and continuation | Ordinary wins / 96 | Conservative wins / 96 | Target by next own turn, ordinary | Target by next own turn, conservative |
| --- | ---: | ---: | ---: | ---: |
| Incumbent road, replan | 44 | 40 | 9 | 3 |
| Alternate road, replan | 47 | 37 | 11 | 3 |
| Incumbent road, follow through | 44 | 40 | 9 | 8 |
| Alternate road, follow through | 47 | 36 | 11 | 6 |

Follow-through changed no actual ordinary decisions and only five incumbent and three alternate conservative decisions. Forcing a payable target improved conservative target realization, but not wins. Neither ranker selected an alternate road on held menus. This rules against advancing these sampled commitments, not against all multi-turn expansion strategies. No whole-game screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_next_turn_settlement_commit --output experiments/challengers/344/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_next_turn_settlement_commit experiments/challengers/344/paired.json --output experiments/challengers/344/audit.json
```
