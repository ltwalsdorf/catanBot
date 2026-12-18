# Challenger 372: same-price trade recipient ranker

Replayed 168 archived Ch371 menus on disjoint boards, exact equal-count directed
trade terms, changing only the recipient. Both branches used the same future
dice, development shuffle and theft generator; no replies were forced. The
small ridge model adds seven public features to a direction/trader-regime
baseline and was frozen after 96 fitting menus, before 72 held menus ran.
Neither sampling nor features depends on private opponent resources or wins.
A realized same-turn point build can occur even if the tested deal fails.

| Held panel | Incumbent wins | Always redirect | Direction baseline | Context ranker | Exact first-deal confirmations, anchor vs redirect |
|---|---:|---:|---:|---:|---:|
| Ordinary, 216 pairs | 62 | 69 | 62 | 65 | 48 vs 6 |
| Conservative, 216 pairs | 82 | 81 | 82 | 83 | 12 vs 6 |

Context ranker edited nine ordinary and five conservative menus. Board-level
95% intervals versus incumbent were roughly −1.00 to +3.78 pp and −1.12 to
+2.05 pp, respectively. Always redirecting lost 3 ordinary and 10 conservative
wins in the fitting fold. In held rollouts it cut same-turn point builds
(ordinary 66 to 24; conservative 48 to 42). Qualification failed because the
ordinary interval includes zero; sparse conditional gains do not establish
whole-game improvement. No prospective screen or release.

1,632 terminal continuations, 816 paired chance tapes. Audit repeated exact
selection and training, and 1,291 tests passed with one skip.

`python -m training train_point_trade_recipient_rank --output experiments/challengers/372/paired.json`  
`python -m training audit_point_trade_recipient_rank experiments/challengers/372/paired.json`
