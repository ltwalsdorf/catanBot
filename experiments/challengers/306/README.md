# Challenger 306: actual city and settlement choices

**Archived, not released.** This run required a real payable city or settlement in each legal move pair, not a future construction proxy. The other move had to come from a different paid action family and score no more than 5.5 points below the incumbent in its existing heuristic. Winning certificates, offers, waits, and late danger states were not eligible. A balanced design assigned city or settlement across all seats, all six opponent orders, and both ordinary and conservative traders. Each qualifying position branched across six matched dice, remaining development-deck, and theft futures. Both branches continued with the incumbent; only their first actions differed.

36 fit boards and 24 untouched boards (seed band 32547000) produced 480 source trajectories but only 11 eligible positions. Every comparison was city versus settlement. The frozen pooled ridge ranker had just four fit positions (three ordinary, one conservative), and the prespecified coverage floor failed. In seven untouched positions the ranker, incumbent, and always-build comparator all tied on aggregate: 16/24 ordinary continuations and 7/18 conservative. These counts do not establish policy equivalence. No full-game screen, mirror, strong validation, or release ran.

A separate no-fit coverage survey used 24 new boards beginning at 32552000. Across 96 games per regime, a legal different-family choice involving a city appeared on 59 ordinary and 61 conservative trajectories; for settlements, 85 and 81. There were nearby paid non-building alternatives in those menus, but the incumbent always preferred construction there, and none of the non-building alternatives passed the raw 5.5-point filter. Only two trajectories per construction stratum and regime had any cross-family option within that filter. So the learning bottleneck was the score filter, not an absence of paid choices. That does not show that the excluded moves would be better; a future comparison should use a predeclared economic criterion rather than raw scores across action types.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_direct_build_rank --output experiments/challengers/306/direct-build.json
OPENBLAS_NUM_THREADS=1 python -m training audit_direct_build_rank experiments/challengers/306/direct-build.json experiments/challengers/306/direct-build.audit.json
OPENBLAS_NUM_THREADS=1 python -m training diagnose_direct_build_coverage experiments/challengers/306/direct-build.coverage.json
```

The audit reproduced the frozen model and paired outcomes, checked balanced strata and disjoint boards, and confirmed all 132 terminal continuations. Full suite: 1,091 tests, one skipped. Website and released policies unchanged.
