# Challenger 269: Temperature for market beliefs

**Decision:** reject: no adaptive market temperature profile cleared both fit controls. Exact incumbent: Robust Evolution 70, `classic-knight-preroll-v1`.

We tested whether ranking ordinary proactive offers with a less concentrated resource-hand estimate improves performance. The exact event tracker remains unchanged. During proactive offer generation only, currently supported marginal hands are temporarily tempered (probability to a power between 0.25 and 1, then renormalized). A fixed-strength control always applies the configured strength to non-singleton support. An adaptive proposal reduces the strength when the support is strongly concentrated, using normalized Gini impurity. Neither invents an infeasible hand. Acceptance, confirmation, counteroffers, and the direct same-turn winning-quote search use the original belief. Score-eight or imminent-win contexts are excluded. Two strengths were fixed before simulated play.

## Matched trials

| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 84, weight-0.45-fixed: 85, weight-0.45-adaptive: 84, weight-0.85-fixed: 84, weight-0.85-adaptive: 85 |
| fit_strict | 120 | incumbent: 39, weight-0.45-fixed: 38, weight-0.45-adaptive: 38, weight-0.85-fixed: 40, weight-0.85-adaptive: 39 |

1,680 complete games, paired natural starting seeds and four focal seats. Mixed opponents are exact incumbent, Graph Imitation and Frozen Planning in six rotations. Strict opponents refuse net-paying accept, counter and confirm actions. Adaptive requires a +0.5-point fit gain over matched fixed temperature, +1 point vs the incumbent, and the existing strict floor before independent screening.

## Independent diagnostic and native Play
- Ordinary, 72 complete paired trajectories, 0 censored:
  - incumbent: 29 wins, 898 offers, 169 confirmations, 0 adjusted marginal evaluations.
  - weight-0.85-adaptive: 29 wins, 887 offers, 172 confirmations, 649 adjusted marginal evaluations; affordability Brier 0.02998 → 0.02983 on 166 selected quotes.
  - weight-0.85-fixed: 29 wins, 894 offers, 174 confirmations, 681 adjusted marginal evaluations; affordability Brier 0.02078 → 0.02223 on 170 selected quotes.
- Strict, 72 complete paired trajectories, 0 censored:
  - incumbent: 22 wins, 925 offers, 88 confirmations, 0 adjusted marginal evaluations.
  - weight-0.85-adaptive: 22 wins, 921 offers, 89 confirmations, 804 adjusted marginal evaluations; affordability Brier 0.03814 → 0.03839 on 202 selected quotes.
  - weight-0.85-fixed: 22 wins, 921 offers, 89 confirmations, 804 adjusted marginal evaluations; affordability Brier 0.03901 → 0.03947 on 202 selected quotes.

Lower Brier is better. Only the audit reads actual rival holdings to label whether a selected quote was payable. The model never sees those labels. Brier before and after uses identical quotes within one variant; differences across variants have selection bias and must not be treated as controlled prediction comparisons. A better affordability estimate is not proof of more accepted trades or higher win rate. Native Play: 16 completed legal games, private opposing hands verified and 174 applicable marginal evaluations. Full tests: 1,002 with one skip. No publish.

- Board log SHA-256: `5ca3ea4ef39cd51c2171a3c9f36cefcdeb958023d05787217766afb25b5249b7`
- Audit SHA-256: `697b8da97771cb995900ba63f205af0b1b0bca3cda731b56fb5ff666c82d780d`
- Native Play SHA-256: `0080fe0d89f3984f3ea559ee1e08940c016781ed46d2193c8b22170776301f92`
