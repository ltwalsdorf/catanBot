# Challenger 303: learn from disagreement between released planners

**Disposition: archived, not released.** Robust Evolution 70 remains the live model. This comparison isolates a single move from Winning Offer 55, not a switch to its policy for the rest of the game.

## Protocol

Use matched four-seat robust-champion trajectories in both ordinary and conservative-trading lineups. In both lineups the actual opponent set includes Robust Evolution 70, Graph Imitation, and Frozen Planning (the conservative wrapper changes trading behavior as in the existing training harness). All six seat orders are balanced. Split by board before fitting: 30 fit boards beginning at 32247000 and 18 untouched boards beginning at 32249000, used in both lineups.

Eligible positions have two distinct legal paid main-turn actions proposed by the two exact released planners, no active offer, at least three focal visible points, and no player above eight visible points. A cloned actor uses Winning Offer 55's parameters and derived weights before choosing, while retaining the incumbent's own information and observation history. The first such disagreement per source trajectory is branched six times with matched dice, remaining development-deck permutations, and theft RNG. Both branches then play the exact incumbent to completion. Offers, wait replacements, and winning certificates are excluded. Public action/context differences are inputs to a pooled ridge fit. The ranker is frozen before obtaining holdout results; it changes a move only at a predicted win-probability advantage of at least two points.

## Findings

384 source trajectories yielded 94 distinct positions and 1,128 complete continuations. 65 positions were fit; 29 were untouched. 52 of the 94 positions were road-versus-road; the two planners did not generate broad decision coverage. Only eight conservative holdout positions qualified.

| Untouched lineup | Simulations per arm | Robust move | Always expert move | Frozen ranker |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 126 | 66 | 62 | 61 |
| Conservative | 48 | 16 | 16 | 16 |

On the two independent ordinary tape halves the ranker was +0 and −5 wins; in the conservative group it was +0 and +0 with four edited positions. Conditional board-bootstrap intervals included zero for both comparisons in both regimes. These are continuation results on sampled disagreement positions, not prospective win rates from opening to finish. The prespecified replication and intervention floor failed; no fresh release screen, mirror, or strong validation was run. No docs, deployment assets, or published checkpoints changed.

Replay with:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_expert_disagreement --output experiments/challengers/303/expert-disagreement.json
python -m training audit_expert_disagreement experiments/challengers/303/expert-disagreement.json experiments/challengers/303/expert-disagreement.audit.json
```

Audit reproduced the frozen weights and outcome summaries, verified artifact hashes, board-disjoint fit and holdout, balanced seats and orders, and the number of terminal continuations. Full suite: 1,081 tests, one skipped.
