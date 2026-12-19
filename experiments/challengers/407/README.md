# Challenger 407: premium-first quotes with one fallback

For an incumbent one-for-one offer, ask for a second copy of the requested resource when the public hand estimate supports payment. Compare that premium alone with a single retry at the original price. The retry requires an explicit rejection by the same partner, a still-payable offer, and an incumbent decision to end the turn; it never interrupts a counteroffer, a funded point, or a certified win. Fit a selector from the first eligible shared state.

48 fit and 72 held boards, all four seats and six opponent orders, ordinary and conservative trading, 2,880 complete matched games.

| Held style | Incumbent | Premium only | Premium + retry | Learned |
| --- | ---: | ---: | ---: | ---: |
| Ordinary, 288 games | 115 | 109 | 119 | 118 |
| Conservative, 288 games | 100 | 96 | 97 | 96 |

In the targeted quote sequences, the retry recovered 33 original-price deals against ordinary traders and 37 against conservative traders. Eleven ordinary premiums closed; no conservative premium closed. The incumbent closed 94/115 exact original-price deals in its eligible sequences; premium-plus-retry closed 44/37 exact deals under either of its proposed terms. Later deals and counteroffers are not counted in these transaction totals.

The fixed policy changed play in 227/233 held games and the learned selector in 88/89; this was not a low-exposure test. Premium-plus-retry gained just under 1.5 points in ordinary play and lost under conservative trading. The learned selector did not beat the fixed policy or shuffled upper comparison. No release.

`OPENBLAS_NUM_THREADS=1 python -m training train_premium_retry_protocol --output experiments/challengers/407/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_premium_retry_protocol experiments/challengers/407/paired.json`
