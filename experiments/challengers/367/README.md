# Challenger 367: Next-turn build options as auxiliary supervision

**Archived.** Next-turn build labels changed one held decision. They recovered two ordinary wins relative to terminal-only fitting, but the resulting ranker tied the incumbent there and lost one strict win. No full-game screen or release.

From 1,344 natural games against the exact incumbent, Graph Imitation, and Frozen Planning, the test chose legal paid roads, bank trades, and development purchases, preserving winning certificates. It fitted 64 menus and held out 48 on separate boards. Four fit and eight held common-randomness tapes per menu produced 1,280 terminal continuations in ordinary and strict trade regimes.

Both rankers used the same feature vectors. One fitted paired terminal wins only. The other used a shared rank-two ridge fit with four auxiliary labels: whether city, settlement, road, or purchase was legal at the first main-phase decision of the focal player's next turn. Labels came from the same terminal branches and were not inputs at decision time. A branch ending before that turn has no next-turn action and contributes zeros to the auxiliary targets. On held tapes 39 of 768 branches ended first and 96 of 384 paired continuations differed in next-turn menu (including missing turns).

| Held regime | Incumbent | Always alternate | Terminal only | With auxiliary labels |
|---|---:|---:|---:|---:|
| Ordinary | 82/192 | 82/192 | 80/192 | 82/192 |
| Strict | 92/192 | 76/192 | 91/192 | 91/192 |

The audit reconstructed the frozen model and held grades. The suite ran 1,280 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_next_turn_aux_rank --output experiments/challengers/367/paired.json
python -m training audit_next_turn_aux_rank experiments/challengers/367/paired.json experiments/challengers/367/audit.json
```
