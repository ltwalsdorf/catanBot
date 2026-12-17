# Challenger 325: outcomes of legal menus the first collector missed

Ch324 established that some legal different-family alternatives were missed by the older global-winner rule or by stopping at the first eligible economic decision. Here, fresh source trajectories separate two recovered pathways and compare each to matched ordinary first-window opportunities:

- **Runner-up:** the best different-family candidate beats the literal incumbent, although the objective's global winner shares the incumbent action family.
- **Later recovery:** the first eligible decision on that turn had no qualifying candidate, but a subsequent unlocked decision has a global cross-family winner. A later runner-up is assigned only to the runner-up category.
- **First-window control:** an original global cross-family winner at the first eligible decision.

The exact same observable standing band, proposal objective and ordered action types are matched within each trading regime. No source trajectory is repeated within a comparison. Fitting determines which matched blocks are available; board-disjoint holdout must have enough supported pairs in those blocks or terminal sampling for that matched comparison is canceled. The comparison measures conditional outcomes within each opportunity type, not the causal effect of its timestamp or an estimated whole-policy win rate.

The compact ridge uses shared economic/action deltas. The richer ridge adds standing, timing and pathway markers. The choices and labels are fit-only before testing on held outcomes, and every pair shares the same future tapes after the single intervention. Guarantees and already funded incumbent point choices remain protected.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_rescued_menu_rank --output experiments/challengers/325/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_rescued_menu_rank experiments/challengers/325/paired.json experiments/challengers/325/audit.json
```

## Held outcomes

The audit reproduced 960 completed terminal continuations per recovered pathway, with 48 fitting and 32 holdout windows per matched comparison. Comparisons can share source boards, so their results should not be pooled as independent measures.

| Recovered class / opponents | Incumbent | Always substitute | Compact | Context |
|---|---:|---:|---:|---:|
| Runner-up / ordinary | 16/48 | 17/48 | 15/48 | 15/48 |
| Runner-up / conservative | 21/48 | 18/48 | 21/48 | 21/48 |
| Later recovery / ordinary | 29/48 | 25/48 | 26/48 | 26/48 |
| Later recovery / conservative | 14/48 | 16/48 | 14/48 | 14/48 |

The added windows did not improve the trained selector against the incumbent in both panels. Separate matched first-window controls are reported in the raw summary. Neither comparison passed the prescribed consistency gate. No prospective screen or release. The full repository suite ran 1,157 tests with one skip.
