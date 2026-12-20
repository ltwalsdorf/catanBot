# Challenger 429: joint project funding in the legal-move ranker

The plain ranker already sees each project’s separate distance from being affordable. That can count the same ore or grain twice. Compare that ranker to one that also sees the combined cost of city + settlement, city + development card, and settlement + development card. Count actual retained cards once after each proposed action. Treat inaccessible construction or an empty development deck as unavailable; this is a funding proxy, not a promise that a follow-up sequence is legal or wise. No hidden information is used by the ranker.

Use the same incumbent move and highest-scored legal alternative in the same cross-family category for all heads. Near/far refers to whether any pair starts within four missing cards. Match a same-capacity placebo that rotates the new features within fit-only trading-style, near/far, and move-family strata. Exact champion, Graph Imitation and Frozen Planning are actual rivals. Compare paired terminal branches under identical future randomness on board-disjoint fit and held samples; do not treat these conditional branches as a full-game win-rate test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_joint_project_gap_rank --output experiments/challengers/429/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_joint_project_gap_rank --input experiments/challengers/429/paired.json --output experiments/challengers/429/audit.json
```

## Results

Each fold used 576 source trajectories on 72 boards, with all four seats in both trading styles. Selected 64 fit menus with six tapes each and 48 held menus with eight tapes each, for 1,536 completed branches. The 192 held matched tapes per style are diagnostics at selected decisions, not independent full-game win-rate estimates.

| Held lineup | Natural anchor | Always try alternative | Plain ranker | Joint funding | Permuted control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 67 | 70 | 66 | 70 | 63 |
| Conservative | 68 | 56 | 69 | 69 | 71 |

The funding head disagreed with the plain head on one ordinary and three conservative menus, below the predeclared six-per-style requirement. It also failed to beat all controls and lost ground to the natural anchor in one tape half of each style. No prospective comparison, release, or Pages changes. The test suite ran 1,433 tests, one skipped, with no failures.
