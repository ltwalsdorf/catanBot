# Challenger 310: equally priced midgame settlement sites

**Archived, not released.** The experiment compared two actually legal connected settlement sites at the same price, never opening placements. The preassigned proposal sought a useful port discount on resources already produced, denial of an opponent's currently reachable legal site, or more diversified production. It capped immediate unblocked production loss and left all guaranteed wins and offers untouched. Only the first move differed; both arms then replanned as the incumbent. Six dice, remaining-deck and theft futures were matched.

A separate 144-game census found at least two eligible funded settlement sites in 38/72 ordinary and 30/72 conservative games. The directional proposal gates generated just four and two distinct alternatives respectively, mostly ports. The frozen fit and holdout runs used separate uncensused boards (36 + 36), balanced by focal seat, opponent order, trading regime and objective. Their 576 source trajectories yielded 43 positions and 516 terminal rollouts. The fit did not cover diversification at all, and the coverage gate failed.

| Untouched group | Continuations per arm | Incumbent | Always alternate | Frozen ranker |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 60 | 37 | 42 | 38 |
| Conservative | 66 | 30 | 29 | 31 |

The ranker did not replicate a positive effect across both tape halves. Across holdout, the alternate sites yielded 144 cards of port discounts versus 115 (measured against the 4:1 rate on actual focal trades in the first eight turns), while observed gain events yielded 942 versus 951 cards. Those mechanism counts don't establish a win advantage. These are conditional rollouts, not prospective win rates. No release evaluation or site changes.

Replay:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_connected_settlement_rank --census --seed 32951000 --fit-boards 18 --output experiments/challengers/310/connected-settlement.census.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_connected_settlement_rank --output experiments/challengers/310/connected-settlement.json
OPENBLAS_NUM_THREADS=1 python -m training audit_connected_settlement_rank experiments/challengers/310/connected-settlement.json experiments/challengers/310/connected-settlement.audit.json
```

The audit reconstructed fit weights and results, confirmed both actions were distinct settlements, and checked balanced assignments and matched terminal labels. Full suite: 1,099 tests, one skipped.
