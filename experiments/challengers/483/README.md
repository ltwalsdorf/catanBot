# Ch483: learn a bank/wait contrast in both directions

A natural incumbent bank exchange is paired with ending the turn. A natural end is paired with the incumbent's best legal maritime exchange. Use the first protected legal menu of each direction in each actual trajectory; select disjoint boards within each market, equal quotas for both directions, balanced seats and opponent orders. Exclude available point builds, certified wins, and large score gaps. Use ordinary and conservative rivals separately, with the exact incumbent, Graph Imitation and Frozen Planning.

The canonical head arranges each paired outcome as wait then bank and learns one score for that contrast regardless of which choice was natural. The conventional head learns alternate minus natural with the direction provided as an input. Both use the same observed legal menus, actor-visible public features and paired terminal outcomes. At inference the canonical gain flips sign when the incumbent already exchanged. Compare to a conventional head with equal edits independently in each direction/market. These are paired terminal diagnostics from single decisions, not full-game win rates.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_aligned_bank_wait_rank --output experiments/challengers/483/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_aligned_bank_wait_rank --input experiments/challengers/483/paired.json --output experiments/challengers/483/audit.json
```

All four coverage cells met quota on 84 boards per fold. The 48 fitting and 40 held menus yielded 1,408 terminal branches. Held natural/fixed/conventional/equal-edit/aligned terminal tallies were 56/53/57/56/57 ordinary and 35/29/33/35/35 conservative, each out of 160 conditional tapes. The aligned head chose one ordinary intervention (wait instead of a natural bank exchange) and no conservative intervention. No prospective comparison or release. Audit verified the fit and eight exact matched terminal menu replays; 1,571 tests passed or skipped (one skip).
