# Challenger 380: exact advisor versus exact incumbent alternative

Would another published policy pick a better specific road or bank trade than the incumbent's own best choice within that action family? The live incumbent supplies the untouched original choice. At the first eligible decision, Winning Offer 55 or Frozen Planning provides a distinct legal alternative of a different family than that original choice. The incumbent's highest-scoring legal road or same-rate bank trade is the exact comparator for the advisor proposal. No funded points, offers or winning certificates are replaced. The advisors only see the focal player's observations. The planned comparison uses the same chance tapes for all three branches with the incumbent continuing each branch.

The gate requires 12 distinct fitting boards in each trading style and eight held boards, out of 72 disjoint boards per panel with four seats and both trading styles. Fitting yielded 10 ordinary and 4 conservative matches; held yielded 6 and 6. Of 26 distinct matches, 20 were roads and 6 were bank trades. No continuations were run, no model was fitted, and no improvement is claimed. The independent audit checked the census and schedule. The full suite ran 1,306 tests with one skip.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_exact_advisor_rank --output experiments/challengers/380/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_exact_advisor_rank experiments/challengers/380/paired.json experiments/challengers/380/audit.json
```
