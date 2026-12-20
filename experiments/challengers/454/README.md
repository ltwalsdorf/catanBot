# Challenger 454: Give a different resource without helping the other player's port

Hold the recipient, requested resource, and 1-for-1 price fixed at a natural domestic offer. Only change the outgoing resource. The comparator keeps the best incumbent valuation among alternative payments. A port-aware nominee must reduce the estimated chance of newly funding an opposing city or settlement through one maritime exchange by six probability points against both choices, without increasing direct build funding by more than two. The rival must already have a port; the estimates are conditional on the rival being able to pay the ask and are computed from the incumbent's public-history beliefs, not unseen hands. Preserve the focal player's point-recipe deficits, certified moves, and positive base trade value. No policy assumes that the offer will actually be accepted.

Collect fitting and held opportunities on disjoint boards in both trading styles against the same three strong opponents, rotating seats and orders. The continuation starts with a literal legal offer, then uses incumbent behavior for actual bargaining, builds, and everything afterward. Log exact completed trades and same-turn focal point builds in addition to terminal continuation wins. Compare heads of identical dimension and edit-matched controls. This is not a full-game strength comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_offer_port_funding_rank --output experiments/challengers/454/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_offer_port_funding_rank --input experiments/challengers/454/paired.json --output experiments/challengers/454/audit.json
```

## Result

Across 84 fitting boards and 672 natural trajectories, neither trading style nominated a qualifying alternative. No terminal labels, fitting, held boards, prospective comparison, or release. An instrumented replay of a balanced 12-board fitting subset found 559 ordinary and 560 conservative focal offers; of these, 43 and 55 passed stage, protection, and exact-price rival criteria. A rival port plus a legal point route was present in 28 and 33; 14 and 25 also left three payable outgoing kinds. None cleared the complete own-value and counterparty-funding filter. This is an opportunity-coverage result, not a strength judgment. Full suite: 1,495 tests, one skip, no failures.
