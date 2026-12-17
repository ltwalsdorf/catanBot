# Challenger 311: Road or development card with both awards in reach

**Disposition: archive only; no release.** Coverage gate: fail.

At the first eligible decision in each source game, compare the incumbent move with an actual legal paid move in the other family. The road must start a concrete legal path to overtake the public Longest Road threshold in at most two placements, including pieces remaining and opponent blocks. The current Largest Army threshold must be reachable with currently played/owned knights plus one or two possible future draws. This is only a public possibility bound; the deck's contents, card availability in time, and opponent responses are not assumed. The focal bot continues as the incumbent after the selected action. Opening and certified wins are not edited.

Each of 36 fit boards and 36 different holdout boards runs all four focal seats in each of two environments. The rivals are the exact released Robust Evolution 70, Graph Imitation, and Frozen Planning; the second environment wraps those rivals in conservative trading. Orders are balanced over complete six-board blocks. Each matched action pair shares six independent dice/deck/theft start seeds. The two tape halves share boards and states, so they are a sensitivity check, not an independent board replication. The ranker is frozen before holdout. The report counts paid menus examined before capture or game over, so those counts are not full-game totals where intervention occurs.

| Fold | Rivals | Source games | Eligible paid menus examined | Matched positions | Paired futures | Incumbent wins | Ranker wins | Always-alternate wins | Incumbent Road | Incumbent Army | Alternate Road | Alternate Army |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fit | ordinary | 144 | 36 | 2 | 12 | 6 | 6 | 5 | 12 | 5 | 12 | 5 |
| fit | strict | 144 | 37 | 6 | 36 | 18 | 21 | 21 | 32 | 17 | 34 | 17 |
| hold | ordinary | 144 | 37 | 7 | 42 | 23 | 23 | 22 | 28 | 19 | 34 | 19 |
| hold | strict | 144 | 34 | 5 | 30 | 22 | 23 | 23 | 23 | 12 | 23 | 13 |

Award columns count branches where the focal player held the award at least once after the chosen action, not number of times awarded. The experiment completed 240 terminal branches. Wins are conditional on these sampled positions, not model-level win percentages. A candidate needs at least eight cases per direction and trading regime on fit and four per direction and regime on holdout, before checking lift versus both baselines. These diagnostics do not qualify a release.

Reproduce from the recorded main commit, with the repository root as the working directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_dual_award_rank --output experiments/challengers/311/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_dual_award_rank experiments/challengers/311/paired.json experiments/challengers/311/audit.json
```
