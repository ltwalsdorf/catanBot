# Challenger 384: balanced bank-or-wait ranking

Challenger 383 had very few cases where the incumbent chose to wait. Here the only paid action is a legal bank or port trade. Compare the literal incumbent action with waiting or with its top legal bank action if it chose to wait. Ignore funded structure points and any action that changes the focal score immediately; keep certified wins and existing protected queues.

Capture the first real position per incumbent action (bank or wait) and standing band (3–4 or 5–7). Sample equal counts for each direction, standing band and trader regime. The two models see the same action features with both rows oriented bank minus wait, and the same canonically sorted public rival features. The second model additionally sees the incumbent's direction and interactions with compact context features. Neither uses opponents' private cards.

The census covered 1,152 natural source games or prefixes across separate 72-board fit and held panels. Select 12 distinct boards per fitting cell and 10 per held cell, permitting a board to recur across cells within the same fold. The sample has 96 fit and 80 held menus, yielding 1,728 complete terminal continuations under shared future tapes. Fit was frozen before held outcomes.

| Regime / incumbent chose | Incumbent | Always switch | Shared ranker | Direction-conditioned |
|---|---:|---:|---:|---:|
| Ordinary / bank | 58/120 | 52/120 | 59/120 | 59/120 |
| Ordinary / wait | 49/120 | 52/120 | 50/120 | 50/120 |
| Conservative / bank | 46/120 | 47/120 | 46/120 | 46/120 |
| Conservative / wait | 35/120 | 29/120 | 33/120 | 33/120 |

Direction conditioning changed just one held decision relative to the shared model, with no win difference. The conservative wait cell did worse than the incumbent. No prospective screen or release. Audit reproduced sampling, the fit and held aggregates. 1,314 tests ran; one skipped.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_balanced_bank_wait --output experiments/challengers/384/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_balanced_bank_wait experiments/challengers/384/paired.json experiments/challengers/384/audit.json
```
