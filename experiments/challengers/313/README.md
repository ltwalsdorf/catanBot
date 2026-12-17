# Challenger 313: Take a point or buy a development card

**Disposition: archive only; no release.**

This is a focused successor to 312's coverage census. Count only two prespecified actual comparisons: on a post-roll main decision, Robust Evolution 70 chooses an affordable city or settlement, and a development-card purchase is also legal. The first such state in each direction per source trajectory counts. No arbitrary score-gap filter is required. Existing same-turn winning sequences are protected. Both decisions cost actual resources; no free roads, trading lobbies or End substitutions enter this test.

The fit and held panels each use 36 disjoint boards, all four focal seats, six balanced orderings and the exact incumbent as a rival alongside Graph Imitation and Frozen Planning. Conservative trading is applied to the three rivals separately from the ordinary group. The support check runs before terminal continuations. Counts below are positions / distinct boards.

| Direction | Fit ordinary | Fit conservative | Held ordinary | Held conservative |
|---|---:|---:|---:|---:|
| city>buy | 47 / 25 | 39 / 24 | 45 / 28 | 45 / 29 |
| settlement>buy | 64 / 30 | 56 / 30 | 80 / 32 | 60 / 29 |

The learnable controls share labels: the compact ranker gets the public successor deltas and incumbent score gap from Challenger 312; the purchase-aware ranker also sees own held/mature and played Knights, public award pressure, available development-card count, and the change in legal project funding after a single frozen non-seven payout. The latter excludes the seven's probability mass and cannot assume specific future card draws or trades. Exact legality and recorded features are verified on deterministic replay. Six matched dice/deck/theft futures use incumbent continuation after the chosen move. Both models are fitted and saved before held labels are generated.

The audit reproduced 1,344 complete terminal branches. These are conditional outcomes at sampled positions. A repeatable benefit over retaining the point, always buying, and the compact control is required before prospective policy testing.

| Fold | Trader behavior | Labeled positions | Paired futures | Take point | Always buy | Compact ranker | Purchase-aware ranker |
|---|---|---:|---:|---:|---:|---:|---:|
| fit | ordinary | 32 | 192 | 117 | 103 | 123 | 125 |
| fit | strict | 32 | 192 | 71 | 73 | 75 | 75 |
| hold | ordinary | 24 | 144 | 57 | 56 | 56 | 56 |
| hold | strict | 24 | 144 | 65 | 75 | 67 | 67 |

Reproduce from the pinned base commit with the new training files applied:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_point_purchase_rank --output experiments/challengers/313/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_point_purchase_rank experiments/challengers/313/paired.json experiments/challengers/313/audit.json
```
