# Challenger 304: rank goal-directed legal moves

**Archived, not released.** Robust Evolution 70 remains live.

Challenger 303 mainly found two released planners proposing different road sites. This run seeks moves from different action families. Each source game is assigned one project: city, settlement, or development purchase. The proposer evaluates legal paid first moves using their actual prices, public production, the finite bank, and whether the chosen project can be completed after a frozen roll with at most one legal maritime conversion. It does not predict an unrevealed development card, assume a successful domestic trade, or force a follow-up. The robber stays in place in this proposal proxy and the seven generates no income; full continuations play every rule. The incumbent's offers, certificates, and immediate finishes remain untouched.

Seed band 32347000; 36 fit boards and 18 independent holdout boards across four seats, six opponent orders, three project assignments, and two trading regimes. Each sampled menu has the incumbent move and one cross-family proposal. The branches share six sampled dice, development-deck and theft futures. Both then continue with the incumbent; the model learns one-move preferences, not a committed plan. All goals met prespecified coverage floors in both lineups, but the realized *first moves* were exclusively bank, buy, or road. A city or settlement goal does not imply a city or settlement as the first step.

432 source trajectories yielded 157 disagreement positions (110 fit, 47 holdout), yielding 1,884 terminal continuations. The frozen fit was audited on both tape halves:

| Holdout lineup | Continuations per arm | Incumbent move | Always goal proposal | Learned ranker |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 156 | 51 | 68 | 59 |
| Conservative | 126 | 46 | 43 | 44 |

The ranker improved ordinary continuations by four wins on each half, but fell below the simple proposal in both. It lost one win on each conservative half and changed only four conservative positions. The prespecified diagnostic gate failed. These are conditional rollout counts, not full-game win rates or evidence that the model qualifies for release. No prospective screen, mirror, or strong validation ran. No runtime or site changes.

Reproduce and audit:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_project_menu_rank --output experiments/challengers/304/project-menu.json
OPENBLAS_NUM_THREADS=1 python -m training audit_project_menu_rank experiments/challengers/304/project-menu.json experiments/challengers/304/project-menu.audit.json
```

Independent audit verified hashes, board separation, scheduled balance, complete matched continuations, cross-family legality boundaries, and exact reproduction of the frozen model. Full suite: 1,085 tests, one skipped.
