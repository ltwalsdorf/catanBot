# Challenger 312: Coverage-first cross-family move ranking

**Disposition: archive only; no release.**

This run completes a deterministic census **before** simulating any alternative's outcome. At the ordinary post-roll main phase, it compares the incumbent's move with the highest incumbent-scored legal move in each other family (city, settlement, road, bank trade, buy development card, end). There is no heuristic-gap or named-award filter. Paid wins and protected sequences are excluded. Each counted row has a directly different public successor feature, such as point total, production, reachable settlement sites, port rates or payment residuals. For each direction, only its first distinct decision per source game is retained.

All four focal seats play with balanced opponent orders on 36 fit and 36 different held boards, with the exact incumbent as an opponent alongside the Graph Imitation and Frozen Planning models. Each source game is played again under conservative rival trading. Up to two directions can be selected by balanced **fit** prevalence; each must have at least 12 fit and eight held positions in each trading regime across at least six and four boards, respectively. Fit directions must exhibit variation in at least two direct successor features per regime. The predeclared cap is 16 fit and 12 held positions per direction and regime, preferring distinct boards. One state cannot be labeled twice in the same source trajectory. If fit-selected directions cannot meet the held coverage or post-deduplication floor, no terminal labels are collected.

| Direction | Fit ordinary | Fit conservative | Held ordinary | Held conservative |
|---|---:|---:|---:|---:|
| buy>end | 134 positions / 36 boards | 129 positions / 36 boards | 129 positions / 36 boards | 129 positions / 36 boards |
| road>end | 133 positions / 36 boards | 129 positions / 36 boards | 130 positions / 36 boards | 134 positions / 36 boards |

The labeler replays exact census choices and features before branching. Each branch uses matched dice, deck, and theft start seeds, then continues as the incumbent after the intervention. The fit ranker is saved before held labels are generated.

The gate scheduled paired futures and the audit reproduced 1344 complete terminal branches. Conditional wins are for the census-selected positions and repeated futures, not fresh whole-game policy wins.

| Fold | Trader behavior | Distinct labeled positions | Paired futures | Incumbent wins | Frozen ranker wins | Always alternate wins |
|---|---|---:|---:|---:|---:|---:|
| fit | ordinary | 32 | 192 | 63 | 66 | 56 |
| fit | strict | 32 | 192 | 71 | 76 | 72 |
| hold | ordinary | 24 | 144 | 79 | 79 | 85 |
| hold | strict | 24 | 144 | 32 | 35 | 39 |


Reproduce from `paired.json`'s base commit with the source files in this archive applied:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_coverage_first_rank --output experiments/challengers/312/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_coverage_first_rank experiments/challengers/312/paired.json experiments/challengers/312/audit.json
```
