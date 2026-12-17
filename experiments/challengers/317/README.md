# Challenger 317: declining the incumbent's negotiated replies

**Status:** Paired decision diagnostic. Publication requires a separate, untouched full-game test of a frozen playing policy.

## Question

Does declining an offer that Robust Evolution 70 would accept or counter improve the chance of winning, particularly when a proposed transfer gives the offer maker scarce city materials and the focal player can fund a city through a local bank or port exchange?

The candidate is literal rejection, not a synthetic counter or a substitute offer. The original incumbent response is the paired control. Positions come from actual replies before anyone reaches nine visible points; guaranteed-win locks remain unchanged. The features use the focal hand, public building/port/production, the offer, and public opponent hand sizes, not opponent resources. The richer model adds recipe deficits, production and replacement costs, and an exact one-exchange city funding check. Paid construction counts from simulator events are outcome diagnostics, never features.

## Reproduce

From repository root, with NumPy and the pinned live incumbent, Graph Imitation, and simulator:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_trade_denial_rank --output experiments/challengers/317/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_trade_denial_rank experiments/challengers/317/paired.json experiments/challengers/317/audit.json
```

The census covers two disjoint sets of 36 boards, four focal seats and six balanced orders, with exact incumbent, Graph Imitation and Frozen Planning opponents under ordinary and conservative trading. The two rejection comparisons were preassigned. The initial gate in `preflight.json` used the generic feature slice for quote shapes; most accepted quotes were one-for-one, leaving only one varying feature in that slice even though board and resource economics differed. No terminal labels were opened. The corrected outcome-free gate measures variation in the preassigned economic features, uses the same boards and the same sample floors, and requires both contrasts to pass. The independent audit checks the correction against the identical census bytes.

The selection takes 16 fitting and 12 held-out positions per direction and regime, all drawn from distinct board groups between fit and hold. Per position, each candidate uses the same six future draws for that exact action pair, and both sides finish with the original incumbent policy. Compact and context rankers are frozen on fit before any holdout terminal labels are generated. Neither the per-position rollout result nor the four-turn construction diagnostic is a head-to-head win rate for a deployed playing bot.

## Held-out results and disposition

| Opponents | Incumbent | Always reject | Compact ranker | Context ranker |
|---|---:|---:|---:|---:|
| Ordinary | 52/144 | 50/144 | 51/144 | 53/144 |
| Conservative traders | 64/144 | 55/144 | 55/144 | 57/144 |

Across the 72 accept-to-reject futures per regime, the original accept led to 72 trade closures. Declining sharply reduced the maker's immediate development-card buys (36 to 0 ordinary, 36 to 4 conservative), but it did not reduce the maker's city count in these windows. The original conservative counters never closed in their 72 held-out futures; early construction was identical on both branches of that comparison. These examples do not establish that simply denying a visible rival resource improves terminal play.

The context ranker added one win in ordinary continuations and lost seven against conservative traders. Neither board-bootstrap interval rules out a tie. No prospective screen, release, catalog change, or Pages data change. Independent replay-data audit verified 1,344 completed branches, frozen fit-only models and exact match with the original no-label census. The full suite passed 1,130 tests with one skip; the five focused trade-denial tests passed independently.
