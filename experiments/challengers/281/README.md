# Challenger 281: can a shared roll fund the whole build?

A shared die roll makes different resources arrive together or on mutually exclusive rolls. This model compares the probability of funding an entire legal recipe with the probability computed from the same marginals treated as independent. It considers one and two normal rolls after a road, bank trade, development purchase, or pass, with the actual inventory and bank left by that move. The two-roll forecast freezes board, bank and robber; a seven is treated as no production in both variants. Both skip any decision with a legal paid point build and do not change player trades or checked wins.

| Profile | Ordinary fit wins / 216 | Strict fit wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 85 | 37 |
| Independent marginals | 89 | 34 |
| Shared dice | 89 | 33 |

All 1,008 fit games completed. Shared dice tied the matched forecast in ordinary games and did not advance to holdout. In the independent diagnostic the shared forecast won 44/96 ordinary and 39/96 strict; the independent forecast won 42/96 and 40/96, and the incumbent won 40/96 in both. No release.

Reproduce from the root: `python -m training train_copayout_funding --workers 7 --output experiments/challengers/281/challenger-281-copayout-funding.json`
