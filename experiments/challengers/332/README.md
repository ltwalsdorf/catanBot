# Challenger 332: does a different opening teach better later moves?

**Archived, not released.** A ranker trained on a mixture of openings did not beat the unchanged champion on unseen outward-road openings against ordinary opponents. It did not advance to a full-game screen.

We simulated 768 source trajectories on 24 fitting boards and 24 separate test boards, rotating four focal seats and both ordinary and conservative tables. The fitting sources were ordinary champion openings and openings played by Winning Offer 55. For the latter we switched to the exact champion's weights at the first safe focal roll from turn 12, preserving the observed history. The second held-out source used a different first setup road when a better legal port route was available, then let the champion make the remaining choices. It actually took a different road in 146 source games. We removed 1,021 candidate positions from the alternate fitting source because the matched incumbent trajectory also reached the same position.

Both learned rankers saw 48 menus: 48 champion menus for the control, versus 24 champion and 24 predecessor menus for the mixed ranker, matched by score band and trading regime. Frozen predictions were checked on 64 held-out menus with four matched futures per menu. In each trial the exact champion continued after one chosen action. The audit verifies 1,352 complete branches and 640 distinct random futures:

| Held source | Trading | Champion | Champion-only fit | Mixed fit |
| --- | --- | ---: | ---: | ---: |
| Champion | Ordinary | 34/64 | 35/64 | 36/64 |
| Champion | Conservative | 24/64 | 26/64 | 26/64 |
| Outward road | Ordinary | 36/64 | 33/64 | 33/64 |
| Outward road | Conservative | 24/64 | 26/64 | 27/64 |

These are conditional one-move continuation results, not game win rates for a shipped policy.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_prefix_transfer_rank --output experiments/challengers/332/paired.json
python -m training audit_prefix_transfer_rank experiments/challengers/332/paired.json --output experiments/challengers/332/audit.json
```
