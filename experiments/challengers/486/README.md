# Ch486: Does an incoming trade fund a reachable point?

From natural Robust Evolution 70 play against one actual Robust Evolution 70, Graph Imitation and Frozen Planning, compare literal available responses to incoming offers. Use the focal hand, offer and public board only. Partitions are 84 separate boards each, all four focal seats and six balanced rival orders, both ordinary and conservative markets (672 natural sources per split). Fit starts at 50547000 and hold at 50549000. Require 7 fit and 6 held independent boards per market and per offer stratum. The literal original response is never overridden during collection.

Funding means that acceptance either completes the exact resource recipe for a currently reachable ordinary settlement or available city, or brings the best such project within one card (near). Neither assumes the site will persist until the focal turn. Reuse the literal accept vs reject/counter pair and take six fit or eight held paired terminal tapes; track what each side actually builds independently. Add real piece availability, road-connected sites and exact bundle shortfall to the prior response feature set. Fit both heads on the same paired win deltas. Compare at a fixed 0.045 margin and against an equal edit budget.

Held coverage (near/funded boards): ordinary 63/46; conservative 73/63. The fit used 28 menus, hold used 24, for 720 conditional terminal continuations total. Held terminal wins out of 96 matched continuations per column per market:

| Market | Natural | Always alternate | Base ranker | Equal edits | Recipe ranker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 35 | 34 | 35 | 35 | 35 |
| Conservative | 19 | 22 | 19 | 19 | 19 |

The recipe head changed two ordinary menus versus equal edit and none in conservative. Against natural, ordinary next focal turn point builds increased from 39 to 45 of 94 reached focal turns, and conservative from 50 to 53 of 94; these are conditional proxies and the recipe head added just one ordinary build over equal edit. No candidate advanced. These are selected post-offer continuations, not full-game win rates, and no public assets changed.

Reproduce from root, with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training train_incoming_point_funding --output experiments/challengers/486/paired.json
    python -m training audit_incoming_point_funding --input experiments/challengers/486/paired.json --output experiments/challengers/486/audit.json
