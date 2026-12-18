# Challenger 369: Learn from a completed construction project

**Archived.** The completed-project label did not produce a reproducible advantage over the incumbent or the terminal-only control. No full-game screen or release.

The census replayed 1,344 exact incumbent games on two disjoint board groups, using ordinary and strict trade rules, all seats and balanced opponent orders. It compared a legal bank trade with a legal paid road or development purchase while leaving guaranteed wins to the incumbent. Before either branch, it nominated one city or reachable settlement using the visible hand deficit and incumbent scoring. Both branches pursued their own unchanged policies; a project counted only if they built that exact site within the following eight turn increments, including the current turn.

The rankers used identical observable inputs. On 64 fit menus, one used paired terminal win labels alone and the other shared a rank-one fit with the realized project label. The project label distinguished 11 of 31 ordinary and 10 of 36 strict win-discordant fit pairs, passing the preset support floor. The win direction agreed with project completion in only six of those 11 ordinary and five of those 10 strict pairs. That is descriptive and does not isolate the project's causal contribution.

| Held regime | Incumbent | Always alternate | Terminal only | With project labels |
|---|---:|---:|---:|---:|
| Ordinary | 98/192 | 102/192 | 100/192 | 99/192 |
| Strict | 65/192 | 69/192 | 64/192 | 65/192 |

The two heads disagreed on three ordinary menus and one strict menu; the auxiliary model did not clear the held threshold. Four fit and eight held paired tapes per menu yielded 1,280 terminal continuations; 137 of 384 held pairs differed in project completion. The audit rebuilt the frozen fit and held counts, and the suite ran 1,285 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_realized_project_aux_rank --output experiments/challengers/369/paired.json
python -m training audit_realized_project_aux_rank experiments/challengers/369/paired.json experiments/challengers/369/audit.json
```
