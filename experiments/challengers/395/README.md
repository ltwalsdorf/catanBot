# Challenger 395: stratified maritime settlement contests

Ch394 undersampled legally contested ordinary sites. This fresh audit samples contested and open targets separately, before terminal outcomes, using the same real city/settlement menus and legal two-action plans. A second outcome records whether any rival actually claims or blocks the exact settlement before the focal player's next turn. A pooled rule and a stratified rule choose a plan only if its fitting advantage over natural play reaches 3.5 percentage points in both trader regimes. Forced and contest-only plans are controls.

168 fitting and 168 disjoint fresh boards (2,688 prefixes or complete sources), all four focal seats, six orders and two trader styles. Ordinary open/contested coverage 70/24 fitting and 76/17 held; conservative 48/24 fitting and 57/12 held. Exactly 12 menus per style/contest cell were selected in each split. 1,872 matched terminal branches completed. Neither learned rule departed from the incumbent.

On held contested menus, forcing the settlement prevented all next-lap blocks (13 to 0 ordinary, 5 to 0 conservative), but focal wins changed from 42 to 43 and 58 to 57 of 96, respectively. On held open menus, always settling fell from 71 to 67 ordinary and 50 to 40 conservative wins. After weighting each stratum by its coverage in the eligible held census, contest-only changed wins by +0.19 pp ordinary and -0.18 pp conservative versus natural play. These are conditional-menu estimates, not whole-game performance. No broader screen or release.

`OPENBLAS_NUM_THREADS=1 python -m training train_maritime_contest_strata --output experiments/challengers/395/paired.json`
`OPENBLAS_NUM_THREADS=1 python -m training audit_maritime_contest_strata experiments/challengers/395/paired.json`
