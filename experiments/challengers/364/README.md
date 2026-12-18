# Challenger 364: Rank victims on the same robber tile

**Archived.** Taking recipe readiness into account did not win more often than the incumbent. No full-game screen or release.

The census replayed 1,344 exact incumbent games on disjoint fit and held boards, with all focal seats, balanced opponent orders, and ordinary and strict traders. From actual late-game robber decisions with a rival at eight or nine, the test kept the incumbent tile and considered a different legal victim there. It excluded focal players at nine and the incumbent's locked sequences. Tile income blocking stays fixed; the immediate change is who loses a card and which card the focal player may gain.

The basic head saw the public point, hand-size and turn-order difference plus the incumbent scoring margin. The richer head also estimated which already-fundable rival build a theft would interrupt and which focal build the stolen card would enable. Those estimates used a normalized public-observation posterior, not the simulator's hidden hands. The two moves shared dice, initial theft quantile and future deck shuffle within each rollout pair. Fitting used 64 menus with four tapes each; evaluation used 48 different-board menus with eight tapes each (1,280 terminal continuations). The highest-score control only switches when the alternate has more visible points.

| Held trading regime | Incumbent | Always alternate | Highest score | Basic | Recipe-aware |
|---|---:|---:|---:|---:|---:|
| Ordinary | 40/192 | 37/192 | 40/192 | 40/192 | 40/192 |
| Strict | 18/192 | 13/192 | 18/192 | 18/192 | 18/192 |

The recipe-aware head switched zero ordinary and five strict menus. Of 384 held pairs, 350 had the same focal win result; there were 13 improvements and 21 losses for always switching. Only two held menus and no fit menus offered a higher-scoring alternative, because the incumbent usually already stole from the leader. The conclusions apply to these conditional menus, not to all robber choices or to full-game win rates. The audit rebuilt the fit-only heads and reproduced held results. The suite ran 1,272 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_robber_victim_finish_rank --output experiments/challengers/364/paired.json
python -m training audit_robber_victim_finish_rank experiments/challengers/364/paired.json experiments/challengers/364/audit.json
```
