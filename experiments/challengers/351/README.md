# Challenger 351: first-roll stratification did not improve the ranker

The outcome-free census of 960 complete source games selected road versus end and bank trade versus end. 48 fit and 32 held menus spanned disjoint boards, four seats, six opponent orders and both trading styles. Both fit methods used exactly 1,056 terminal branches, paired on deck, future theft randomness and the entire dice suffix. The stratified method weighted all eleven possible first totals by their exact probabilities. The 512 held branches used fresh independent, identically distributed dice shared by both fitted policies.

| Held source style | Incumbent | Always end | IID ranker | Stratified ranker |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 33 | 31 | 32 | 33 |
| Conservative | 47 | 45 | 46 | 45 |

There were 128 conditional continuations per arm in each trading style. Relative to the incumbent action, the stratified policy edited zero ordinary and three conservative menus; the IID model edited three and six. Mean squared terminal-effect prediction errors against independent held labels were 0.00894 (IID) vs 0.01249 (stratified) for ordinary, and 0.01912 vs 0.03130 for conservative. This is a noisy diagnostic, not an estimate of full-game playing strength. Neither model qualified for promotion.

The independent audit rebuilt both models on fit boards only, verified the exact dice weights, and checked exact branch equality whenever the forced first roll matched the IID first roll. The full suite ran 1,234 tests with one skip. No changes to the published site or model.
