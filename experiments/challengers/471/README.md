# Challenger 471: First settlement under one plausible rival deviation

For a first pick with intervening snake selections, forecast the second pick with all three existing public rival draft styles. Also forecast a separate scenario for each intervening turn in which that opponent chooses their second-ranked legal site, then everyone resumes the same style. A nomination must raise the average of the worst third of these single-deviation opening pair values by at least .15, while sacrificing at most .20 nominal value. The literal incumbent pick remains the control. The last seat's back-to-back turns are not eligible.

Record actual first/second setup decisions and conditional terminal outcomes on matched tapes, letting the exact incumbent and the three actual rivals make all later choices. Use fresh board-disjoint 48-board fitting and held bands, three eligible seats, all six balanced rival orders and ordinary/strict markets. Require eight qualifying distinct boards per market, select up to 12 with seats balanced, eight terminal pairs per menu.

Use the same labels to fit a compact ridge with nominal features alone and one with added robustness features. Compare the latter with the nominal ranker and a descriptive control with exactly the same held edit budget. The forecasts are candidate features, not probabilities of opponent behavior. Conditional outcomes cannot establish full-game superiority.

```sh
python -m training train_snake_single_pivot_rank --output experiments/challengers/471/paired.json
python -m training audit_snake_single_pivot_rank --report experiments/challengers/471/paired.json --output experiments/challengers/471/paired.audit.json
```

## Results

At least one seat qualified on 24/48 fitting and 25/48 held boards in each market. Across 12 held menus per market, natural / always alternate / nominal head / equal-edit nominal / robustness head terminal wins were **38 / 37 / 37 / 35 / 35** ordinary and **29 / 24 / 24 / 21 / 22** strict, of 96 matched tapes each. The robustness head differed on two menus per market from the equal-edit control and did not improve on natural play in either market. Across the 12 held draft positions (the same draft behavior in both trade modes), the alternate improved the actual two-settlement proxy value 8 times and worsened it 4 times, mean +.241 in proxy units. The proxy movement did not translate into more terminal wins on held decision replays. No prospective comparison or release.
