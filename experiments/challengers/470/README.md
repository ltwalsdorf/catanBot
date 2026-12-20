# Challenger 470: Stratify hidden draw types in the offline purchase teacher

The live policy does not get to see the next development card or the composition of the remaining deck. This study tests whether spending the **same** offline label budget on conditional draws gives better supervised labels for buy-versus-wait decisions. Collect the first exact unprotected legal pair as in Ch469, on new boards, before inspecting any deck labels. Features and fitted inputs remain the original acting observation only.

For a fit menu with K card types in the true residual deck, compare K independent reshuffles to one draw of each of the K types. For the latter, remove one copy of the chosen type, uniformly shuffle the remainder, put that type first, and weight the resulting paired terminal difference by its exact residual-deck count. These counts are simulator-only nuisance weights; no ranker feature or held filter uses them. Share the dice, random theft and exact initial deck within each buy/wait pair, while using independent teacher and held tape bands. The individual first deck draw is defined for both arms even if waiting changes who ultimately draws it.

Use 60 fit and 60 held boards, all seats, all six balanced actual incumbent / Graph Imitation / Frozen Planning orders, ordinary and strict markets. Require 10 boards in each market and select up to 12; use ten untouched, unstratified paired continuations per held menu. Compare the stratified head against both the independent-shuffle head and the latter at the same held edit budget. Conditional terminal outcomes are diagnostics, not prospective game win rates.

```sh
python -m training train_stratified_deck_buy_rank --output experiments/challengers/470/paired.json
python -m training audit_stratified_deck_buy_rank --report experiments/challengers/470/paired.json --output experiments/challengers/470/paired.audit.json
```

## Results

Coverage reached 60/60 boards in every partition and market. The fitting arms each used 108 matched pairs (55 ordinary, 53 strict). Held, out of 120 independent matched tapes per market:

| Market | Natural | Always alternate | IID fit | IID fit at same edit budget | Draw-stratified fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 53 | 55 | 56 | 55 | 52 |
| Strict | 52 | 48 | 49 | 54 | 51 |

The stratified head and its equal-budget control each edited six held menus per market, disagreeing on ten ordinary and eight strict menus. Despite genuine decision changes and equal simulation budgets, the stratified design recovered fewer terminal wins than its equal-edit control in both markets. No prospective trial or release.
