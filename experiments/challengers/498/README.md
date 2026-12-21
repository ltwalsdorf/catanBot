# Ch498: Late maritime trades versus ending the turn

Use two pressure cells nominated by Ch497: a legal bank/port trade is the incumbent's natural choice, a genuine end-turn alternative is available, and the leading rival has 8–9 visible points while the incumbent has 5–8. Fit separately balanced close (at most one point behind, including tied or ahead) and behind (at least two points) samples per market. Match Ch497's action checks, protect winning lines and replay the exact menu before forking.

Fit and held boards start at 51747000 and 51749000; each block covers 84 boards, four seats, six rival orders, and both ordinary and conservative trade rules. Each fit cell uses three prefixes where unchanged incumbent play lost within four turn increments and five other prefixes, with no board reused within a market across cells. The representative head reweights these shared paired decision labels using the fit census's observed urgent-loss fraction; the enriched head gives urgent cases half the mass in each cell. Urgency selects or weights fitting examples only. Neither urgency nor market identity is used to score a live action. Matched terminal labels use new common exogenous tapes.

Held selection is board-disjoint and based only on legal context, with six menus in each market/pressure cell. It does not record the natural game's winner or use outcome enrichment. The equal-edit control matches the enriched head's edit count. Conditional outcomes are diagnostics and are not prospective policy win rates.

```sh
python -m training train_pressure_trade_wait_rank --output experiments/challengers/498/paired.json
python -m training train_pressure_trade_wait_rank --output experiments/challengers/498/paired.json --audit
```

## Result

32 fitting and 24 held menus yielded 384 paired tapes and 768 terminal continuations. Held ordinary natural/fixed wait/representative/equal-edit/enriched were 34/31/34/34/34 of 96, and conservative were 26/16/27/26/26 of 96. The enriched head made one ordinary edit and no conservative edits, choosing exactly the same actions as its equal-edit control. No prospective test or release.
