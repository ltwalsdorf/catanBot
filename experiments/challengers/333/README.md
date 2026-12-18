# Challenger 333: do roads pay off after opponents move?

**Archived, not released.** The ranker that considered near-term settlement opportunities lost one terminal win per regime against unchanged play (44 vs 45 ordinary, 29 vs 30 conservative, 96 matched futures per regime). A terminal-only ranker tied ordinary and lost one conservative win. Neither advanced to whole-game validation.

We sampled 480 champion trajectories across 30 fitting boards and 30 different diagnostic boards, rotating all four seats and the six opponent orders under ordinary and conservative trading. For each sampled decision, one legal road opened a settlement site; the other choice was the incumbent or a legal bank trade, development-card purchase, or end turn. Both branches continued with the incumbent. We recorded whether an opponent owned a building within the blocking distance by the next focal roll, whether the target was actually available and affordable at the next focal main phase, whether the bot built on a target by the end of the next lap, and who eventually won. A branch that ended before a milestone has no observation for that milestone. All outcome information was used only as labels.

- On the held boards, roads increased funded-or-built target outcomes from 30 to 35 ordinary and from 14 to 22 conservative. The road added no terminal wins in the nine ordinary matched pairs where a road alone produced the near-term outcome, and lost one win in the ten such conservative pairs.
- Rival blocking was rare: zero road branches in ordinary play and three under conservative trading had a target blocked by the observed next focal roll. The near-term objective may distinguish reachable sites, but these data did not support using it to prefer more roads.
- The audit verified 936 complete branches on 468 distinct paired futures and reproduced both fit-only models. These are single-action comparisons, not estimates of the released or candidate policy's full-game win rate.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_frontier_realization_rank --output experiments/challengers/333/paired.json
python -m training audit_frontier_realization_rank experiments/challengers/333/paired.json --output experiments/challengers/333/audit.json
```
