# Challenger 467: The value of keeping two point recipes open

Buying a point now may change the odds of affording a second one on the next turn. Compare choices at natural city or settlement menus with three arms: the incumbent's literal choice, the choice maximizing the chance of one dedicated legal recipe, and the choice maximizing the probability of being able to afford **either** recipe after seeing the rolls. The last probability counts simultaneous city and settlement eligibility once, retaining the option to choose later. Keep only menus where the three actions differ and the joint arm strictly improves the predicted union over the dedicated arm. Exclude protected lines and changes in the Longest Road holder.

The projection enumerates the four-roll joint receipt distribution with fixed public board, current robber and bank stock after the purchase, including seven as a zero-production roll. It includes joint payouts from tiles on the same roll and short-supply allocation per roll but does not project stock depletion between rolls, robber movement, discard, or speculative trades. It is a proposed ranking proxy, not an exact probability of the subsequent game.

Census 84 fresh boards, all seats, six balanced orders of real Robust Evolution 70, Graph Imitation and Frozen Planning, ordinary and strict trading. Label at most 12 distinct boards per market on eight matched continuation tapes. After the initial legal purchase, all play is natural. Record payable point recipes and actual point builds during the next focal turn. Terminal outcomes are conditional on selected menus, not a prospective whole-game comparison.

```sh
python -m training train_point_recipe_option --output experiments/challengers/467/paired.json
python -m training audit_point_recipe_option --report experiments/challengers/467/paired.json --output experiments/challengers/467/paired.audit.json
```

## Coverage and outcome

Zero of 336 ordinary trajectories and one of 336 strict trajectories contained a qualifying menu. Across the eight matched tapes at that one menu, natural / dedicated / joint reached a payable point recipe on the next own turn 0 / 5 / 4 times and built 0 / 5 / 4 times. Terminal wins were 1 / 0 / 2. No arm had both recipes payable. This is one repeatedly sampled board decision, not eight independent positions. Too little coverage for fitting or a prospective policy comparison; no release.
