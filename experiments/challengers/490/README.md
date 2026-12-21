# Ch490: Does modeling outcome changes separately help choose buy vs wait?

Use the exact Ch469 legal buy-or-end menu, ignoring certified winning lines. Compare ordinary terminal-delta ridge fitting with a two-part fit: probability that the paired tape produces different terminal wins and signed preference conditional on those outcomes differing. Multiply the two predictions to recover the expected signed win difference. Fit both on identical actor-visible features and tapes, including only verified fit labels from Ch469 (28 donor menus, 224 tapes). Controls include direct ridge, conditional sign alone and equal edit budgets.

Run 72 fresh fit and 72 fresh held boards at 50947000/50949000, all focal seats and all six balanced orders with robust incumbent, Graph Imitation and Frozen Planning rivals in both markets. 1,152 natural source games; 28 fit and 24 held menus with 416 new paired tapes, 832 terminal continuations. Held results are conditional on selected decision prefixes:

| Market | Natural | Always alternate | Direct ridge | Conditional sign | Factorized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 41/96 | 51/96 | 44/96 | 48/96 | 41/96 |
| Conservative | 37/96 | 38/96 | 36/96 | 38/96 | 37/96 |

20 and 31 of the 96 matched tapes disagreed in each market. The factorized head made zero edits in both markets at the predeclared threshold, so the equal-budget controls also matched natural. No advance or full-game strength conclusion. Do not lower the threshold on these held data.

Reproduce with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training train_buy_wait_discordance --output experiments/challengers/490/paired.json
    python -m training train_buy_wait_discordance --output experiments/challengers/490/paired.json --audit
