# Challenger 300: do whole-policy differences repeat across game worlds?

Challenger 299's hindsight choice looked much better than a learned policy
selector. Hindsight can simply pick the luckier outcome. This experiment
measures how much board-to-board advantage survives new randomness.

- Compare exact live Robust Evolution 70 and Winning Offer 55 from setup
  through terminal win, with the usual three opponents including the live
  champion. Play all four focal seats and all six opponent order permutations,
  balanced by six-board blocks. Run both ordinary and conservative-trader
  opponents on the same boards. Thirty boards fit; eighteen disjoint boards
  audit. Each board/seat/regime pair is played across six future worlds,
  matching dice, initial development order and theft RNG across the strategies
  within each world. Branch divergence can still change which events occur.
- Train the same compact two-head board-only selector as the prior experiment
  using means over the six development worlds, with no test board input to the
  coefficient fit. Freeze the selector and fixed best before the audit.
  Separately, on the held boards only, choose the strategy with more wins in
  the first three worlds (tie retains incumbent) and evaluate that hypothetical
  board choice on the final three. This is a diagnostic for repeatability,
  not a strategy with information available before a real match.
- Report net wins, paired sign concordance and cross-half board correlation.
  Sealed selector needs positive gains versus both incumbent and fit-selected
  fixed best in each half and both opponent styles before more validation.
  Keep unaltered release requirements.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_policy_replication --workers 7 --output \
  experiments/challengers/300/challenger-300-policy-replication.json
```

## Outcome

Completed 2,880 fit games and 1,728 held games. The frozen selector kept
Robust Evolution 70 in every held context. Winning Offer 55 tied Robust
164/432 in ordinary games and lost 133 to 162/432 in strict. Across-board
first/second-world-half correlations were −0.014 ordinary and +0.148 strict.
On boards selected for Winning Offer by the first half, apparent advantages
of eight ordinary and five strict wins became +3 and −2 on the unused
second half. That diagnostic did not support a repeatable improvement
against both opponent styles. No release.

Verified all 4,608 terminal games, disjoint boards, matched opponent-order
balance and model/data replay. Full suite: 1,074 tests, one skipped.
Labels SHA-256: `1f5cd57a42cd000b78c6436f0e128c820a040dddb28302ab28d6f87ff86eb0b4`.
