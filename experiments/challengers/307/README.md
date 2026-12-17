# Challenger 307: legal moves that preserve a funded build

**Archived, not released.** Instead of comparing incompatible heuristic scores, this experiment only postpones a paid city or settlement if buying a development card, building a road, or trading with the bank leaves that exact site immediately legal and affordable. It pays the exact resource costs and does not assume any particular development draw. Construction is not forced on the following action. The three alternative families were assigned before observing each position, and the existing score only chooses among moves within the assigned family. Near wins, existing proofs, active offers, and waits remain outside the experiment.

36 fit and 36 board-disjoint holdout boards, balanced by exact opponent order, focal seat, trading regime, build type and alternative family. Each position uses six matched dice, remaining deck, and theft futures. Both arms continue with the incumbent after the one intervention. 576 source trajectories produced 84 positions (37 fit, 47 held), all past the scheduled coverage floor, and 1,008 complete terminal continuations.

| Holdout lineup | Continuations per arm | Incumbent | Always defer | Frozen ranker |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 96 | 47 | 48 | 47 |
| Conservative | 186 | 88 | 80 | 88 |

The ranker tied in both independent tape halves for both lineups and changed only two ordinary and seven conservative positions. Deferring led to the two compared moves both happening on the starting turn in 276/282 continuations, versus 144/282 for build-first. The exact site was built within eight global turns in 276/282 defer and 282/282 incumbent continuations. The effect was mostly order, not a new construction strategy. No prospective or release benchmark was run.

Replay:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_preserved_build_rank --output experiments/challengers/307/preserved-build.json
OPENBLAS_NUM_THREADS=1 python -m training audit_preserved_build_rank experiments/challengers/307/preserved-build.json experiments/challengers/307/preserved-build.audit.json
```

The audit reproduced the frozen weights, outcome summaries, assignment balance, terminal tapes and hashes. Full suite: 1,092 tests, one skipped. Website and released model unchanged.
