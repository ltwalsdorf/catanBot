# Challenger 469: Development card now or hold for next turn

At the first unprotected natural buy-or-end decision where both actions are legal and no city or settlement can be bought outright, keep the incumbent move and the exact opposite. After this single change, all play is natural. Reuse each dice/future tape within the pair. Compare terminal-win-only fitting to two small fixed auxiliary signals: public point gain by the ends of the next two focal turns, or that gain net of the largest rival's point gain. Both favor the earlier horizon two to one, clip the paired difference and add at most .18 to a terminal label. Early finishes carry their final public points forward. Rankers share the exact legal menus, features and ridge penalty.

For each disjoint 60-board fit/hold band, use all focal seats and all six balanced exact incumbent / Graph Imitation / Frozen Planning opponent orders in both trade styles. Require 10 distinct boards per market; sample up to 14 per market and balance the natural action type before looking at labels. Use eight matched tapes per menu. Alongside the full terminal ranker, compare each new ranker against terminal scores given the same number of edits as a descriptive control. Judge these predictions on actual conditional terminal wins, not the auxiliary score or a full-game win rate.

```sh
python -m training train_buy_wait_race_value --output experiments/challengers/469/paired.json
python -m training audit_buy_wait_race_value --report experiments/challengers/469/paired.json --output experiments/challengers/469/paired.audit.json
```

## Results

Both markets had qualifying positions on all 60 boards in each partition. Every sampled natural action was a buy, so the experiment only supports natural buy versus forced wait, not the reverse. Held totals per policy out of 112 conditional tapes:

| Market | Natural | Always wait | Terminal | Own points | Terminal at own edit budget | Race | Terminal at race edit budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 46 | 51 | 48 | 48 | 48 | 51 | 51 |
| Strict | 34 | 32 | 35 | 36 | 36 | 35 | 35 |

Each auxiliary arm changed its number of edits but selected exactly the same menus as its equal-edit control in both markets. The additional supervision supplied no new ranking decision on the held sample. No prospective test or release.
