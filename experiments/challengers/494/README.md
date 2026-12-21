# Ch494: Rank a second legal decision across prefix distributions

Ch493 found repeatable `bank>end`→`bank>end` and `road>end`→`road>end` menu coverage. On new boards, Ch494 learns whether to accept the later alternate after either first-prefix action. The incumbent selects all intervening actions. Each selected later menu is labeled by replaying each of its two legal actions, followed by the incumbent to termination, with paired dice/deck/theft seeds independent of the first-prefix tape. Menus with legal immediate point builds or protected wins remain excluded.

The fixed 84-board fitting and 84-board held blocks start at 51347000 and 51349000. All seats and both trading policies are represented. For each market, direction and prefix arm, select four qualifying menus from distinct boards within that market and fold. The fitting target is mean paired win difference. Ridge heads use only the board-facing action contrast and focal context already available in the simulator's decision view. Neither prefix arm nor market identity is a prediction feature. The heads are fitted on only natural prefixes, only swapped prefixes, or a balanced pool. Equal-edit comparators use the same held edit counts as the pooled head, not outcome-based selection. This equalizes decision budget, not fitting-label budget.

The conditional terminal outcomes address only selected later menus. They are not prospective game win rates or a release benchmark. No production files are changed.

```sh
python -m training train_second_menu_rank --output experiments/challengers/494/paired.json
python -m training train_second_menu_rank --output experiments/challengers/494/paired.json --audit
```

## Result

32 fitting and 32 held menus produced 448 paired terminal tapes (896 terminal continuations). Across both prefix arms, ordinary held natural/fixed alternate/natural-prefix-only/swapped-prefix-only/pooled totals were 53/51/52/54/54 of 128. Conservative totals were 34/36/31/34/34 of 128. The pooled head made one ordinary edit and no conservative edits, matching the swapped-only comparator's equal-edit action set in both markets. No prospective test or release followed from this result.
