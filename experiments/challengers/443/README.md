# Challenger 443: Spend wood and brick now, or save them?

Compare the incumbent's paid road with ending the turn. Keep guaranteed plans, immediate award changes, roads under an incumbent award, and roads within one edge of claiming the award out of the experiment. Fit two identical ridge models on common terminal branches. One sees the ordinary action features; the other also sees new buildable sites, further road expansion, road-race standing, build recipe gaps, wood/brick inventory and public port rates. Compare to literal road, always waiting, and an edit-matched ordinary head.

A separate diagnostic records whether the focal player adds a settlement or city point before its third subsequent turn begins. The branch retains the diagnostic if it succeeds before an early terminal, and otherwise censors early termination. Only paired observable diagnostics are compared. Neither that diagnostic nor small conditional terminal counts are a prospective win-rate test. Training and held boards are disjoint, all four focal seats and balanced rival orders, actual exact champion/Graph/Frozen opponents, both trade styles.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_road_wait_conversion --output experiments/challengers/443/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_road_wait_conversion --input experiments/challengers/443/paired.json --output experiments/challengers/443/audit.json
```

## Result

Each fold used 60 boards and 480 source trajectories. Thirty-two fit and twenty-four held menus produced 1,088 conditional terminal branches. These are held wins on 144 matching tapes per trade style.

| Style | Natural road | Always wait | Ordinary ranker | Edit-matched ordinary | Construction ranker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 70 | 61 | 70 | 72 | 67 |
| Conservative | 64 | 60 | 64 | 62 | 63 |

Waiting also did not improve near-term structural conversion on matched observable outcomes: ordinary 31 versus 32 natural on 135, conservative 45 versus 53 on 142. The construction ranker made two edits per style and did not advance. No prospective win-rate test or release. Full suite: 1,464 tests, one skipped, no failures.
