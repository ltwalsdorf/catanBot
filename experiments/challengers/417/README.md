# Challenger 417: a lower-tail portfolio of affordable projects

At an unlocked economic main-phase decision, generate alternatives from the whole legal economic menu (city, settlement, road, bank exchange, development purchase, or end), before any heuristic-gap filter. In each deterministic afterstate, enumerate the 36 weighted dice combinations using frozen public production, the existing robber location, and finite bank supplies. For each roll count how many of city, settlement, or development purchase would be individually legal and affordable. This counts alternative projects, not simultaneous purchases. Seven is treated as no production; discards/robber effects, rival actions, future trades, and stochastic card draws are not forecast in this proposal feature.

The two equal-size learned menus share the alternative with the highest expected project breadth. The score control adds the remaining action with the highest incumbent score. The downside menu adds the remaining action with the largest average breadth among the worst nine dice combinations. Sample only menus where that downside slot differs and improves over the score slot on its own proxy. Winning certificates, simulator legality, and terminal outcomes stay under the incumbent and matched simulator. The proposal method differs from Ch413's displacement within a single other family: these alternatives can span types and are selected by probability of funded options, rather than feature-space distance.

Collect disjoint fit and held boards on exact Robust Evolution 70, Graph Imitation, and Frozen Planning, also wrapping rivals in a conservative trading style. Retain first qualifying positions for incumbent wait and incumbent paid moves (internally named exchange/build to reuse the balanced shortlist panel). Fit identical ridge heads from equal-size menus and budgets, on the same matched terminal branches. The paired gate requires the downside head to actually use its exclusive slot and disagree with the score head at least six times per style, beat the incumbent and all simpler controls by at least two wins, and avoid losses in either tape half. This is a diagnostic before any prospective game screen.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_roll_portfolio_shortlist --output experiments/challengers/417/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_roll_portfolio_shortlist --input experiments/challengers/417/paired.json --output experiments/challengers/417/audit.json
```

## Result

The 96 fit boards supplied 768 natural source trajectories. Qualifying paid-decision menus appeared in 289 ordinary and 267 conservative games, spanning all 96 boards in both. No qualifying wait menus were found, so the preregistered balanced comparison stopped before touching any holdout boards.

A separate **paid-only fit diagnostic** used 24 independent menus per style from the fixed fit census. Each menu received six common tapes across four actions (288 tapes, 1,152 terminal branches). The learned downside head used its exclusive slot in only one ordinary and two conservative menus. On this training sample it won 74/144 vs anchor and score control 73/144 in ordinary play, and 58/144 vs both references at 59/144 in conservative play. These are in-sample results, not improvement estimates. The adequate source coverage does not translate to adequate learned intervention. No holdout or full-game screening, release, or Pages changes. The full suite ran 1,405 tests with one skip.

Reproduce the companion fit via `python -m training train_paid_portfolio_fit --input experiments/challengers/417/paired.json`. Rerunning the audit verifies both the unchanged original protocol and the fit-only companion.
