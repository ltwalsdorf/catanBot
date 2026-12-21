# Ch491: Full-game test of the first legal buy-or-wait substitution

Freeze the literal Ch469 buy/end pair and all eligibility/protection checks. On the first eligible focal main-phase choice only, take the legal alternative; play the exact incumbent otherwise. No fitter, margin adjustment or later substitution. In practice every eligible intervention skipped a development card the incumbent would have bought; these results do not compare speculative early buys against waiting.

Paired games share board, focal seat, opponent ordering, initial deck and independent matched dice. Two disjoint 252-board panels (seed starts 51047000 and 51049000); four seats each, six orders, one exact Robust Evolution 70, Graph Imitation and Frozen Planning as actual rivals. Six exact shards. There were 1,008 completed games per policy per lineup (4,032 total), none unfinished. Unedited trajectories remained exactly identical.

| Lineup | Substitute once | Robust Evolution 70 | Difference | Paired board 95% interval | Edited games |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 398/1,008 | 428/1,008 | -2.98 pp | -5.87 to -0.08 pp | 933 |
| Conservative traders | 308/1,008 | 353/1,008 | -4.46 pp | -7.55 to -1.38 pp | 931 |

Neither reached the frozen +1.5 pp advancement gate. No final/mirror panel and no release. The favorable Ch490 selected-prefix result does not generalize to skipping the first natural purchase in full games. Do not retune or extend this candidate on these panels.

Reproduce from repository root with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training validate_buy_wait_once --shards 0 1 2 3 4 5
    python -m training audit_buy_wait_once_panel --output experiments/challengers/491/audit.json
