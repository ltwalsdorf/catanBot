# Challenger 272: train economy tempo and negotiation pricing jointly

Used the unchanged deployed planner and selected four multiplicatively perturbed weight sets around Robust Evolution 70. The economy axis favors roads and resource diversity over development cards and city-resource preference, or the reverse; the negotiation axis raises or lowers the minimum, premium, scarcity, protection, and counteroffer-risk weights together. Trade defense, same-turn win settings, and action legality were unchanged; altered weights can still affect which moves the existing planner selects.

## Fitting

Four focal seats and all six opponent orders against Robust Evolution 70, Graph Imitation, and Frozen Planning. The trade-resistant condition rejects offers that would cost a rival a net card. Ordinary final wins, the weaker of two blocks containing all six orders, and strict wins determined the ranking. The first block contains 30 boards, the second 24.

| Profile | Ordinary | Trade-resistant | Ordinary board-block gain | Eligible |
|---|---:|---:|---|---|
| incumbent | 83/216 | 42/120 | Reference | Reference |
| expand-repriced | 78/216 | 44/120 | -0.83 pp, -4.17 pp | False |
| expand-liquid | 75/216 | 45/120 | -3.33 pp, -4.17 pp | False |
| develop-repriced | 91/216 | 38/120 | +5.83 pp, +1.04 pp | True |
| develop-liquid | 79/216 | 38/120 | -1.67 pp, -2.08 pp | False |

The paired difference in the effect of higher pricing between expansion and development was fit: -4.17 pp (approximate 95% interval [-10.07 pp, +1.73 pp]); fit_strict: -0.83 pp (approximate 95% interval [-5.81 pp, +4.14 pp]). These are descriptive in-fit contrasts, not independent evidence of an interaction.

## Validation and decision

- screen: 186/432 vs 187/432, -0.23 pp (paired 95% interval [-3.79 pp, +3.33 pp])
- conservative: 47/144 vs 53/144, -4.17 pp (paired 95% interval [-10.49 pp, +2.16 pp])

**reject: champion screen.** Not released; Play and the View history were left untouched.

## Independent behavioral audit (not a release gate)

The audit compares the frozen chosen or diagnostic profile against the incumbent and the same economy weights with the opposite price setting. A premium quote means the bot requested more cards than it gave. Counts are from each policy's own games and do not imply a causal response to identical offers.

Ordinary: 72 complete matched games per profile; 0 matched cancellations.

| Profile | Wins | Roads | Cities | Dev buys | Quotes | Premium quotes | Accepted/confirmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| develop-liquid | 30 | 562 | 119 | 387 | 1125 | 603 | 314 |
| develop-repriced | 30 | 553 | 121 | 384 | 1127 | 627 | 294 |
| incumbent | 30 | 567 | 113 | 335 | 1090 | 597 | 307 |

Strict: 72 complete matched games per profile; 0 matched cancellations.

| Profile | Wins | Roads | Cities | Dev buys | Quotes | Premium quotes | Accepted/confirmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| develop-liquid | 34 | 516 | 148 | 400 | 1318 | 742 | 234 |
| develop-repriced | 38 | 534 | 146 | 395 | 1347 | 813 | 238 |
| incumbent | 28 | 541 | 140 | 370 | 1331 | 805 | 230 |

Native Play interface: 16 complete games across all human seats; legal bot actions and hidden hands verified. Test suite: 1,011 tests ran successfully, one skipped.

Raw board archive SHA-256: `c42147510619cae566afc81a6e7f47f54561b225a8b8a2c4f56ee4da39f3cf0f`.
Audit archive SHA-256: `fb72cadb29446fa35ab779b97e0a777c741db007e30a8469028ff66d566eda06`.
Native smoke SHA-256: `df83ec432034bd761007747d41f0a92375729406a9158573c4a89101852597c2`.
