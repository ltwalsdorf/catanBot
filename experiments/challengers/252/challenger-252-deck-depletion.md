# Challenger 252: price legal development purchases with public card depletion

**Rejected at fit; no release.** Robust Evolution 70 already estimates the next Knight's contribution to the Largest Army race. This test asks whether publicly played card types improve valuation of the whole deck relative to the same adjustment using only private holdings, without changing the incumbent's thresholds for trading, card play or certified finishes. Ch17 used a public-deck model with an older architecture and more simultaneous changes; Ch210 tested whether the age of rivals' face-down cards helped predict hidden point draws.

The residual is an exchangeable prior over stock and opponents' face-down holdings, not an exact next-card posterior. Public plays and the focal seat's hand are the only removed types. Buying is eligible only after three public plays, with a legal purchase but no immediately legal paid point, outside the late-game proof region. The adjustment uses the same context-specific utilities, shrinkage and legal menu for both arms; only the public-count subtraction changes. The overlay does not pass an explicit table of road lengths to the inherited score function, so the exact test is of this reranker as implemented, not of a globally rescored action policy.

| Profile | Ordinary wins / 216 | Strict wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 88 | 39 |
| Weight 4, own only | 89 | 39 |
| Weight 4, public plus own | 89 | 41 |
| Weight 9, own only | 88 | 39 |
| Weight 9, public plus own | 88 | 38 |

All 1,680 natural games finished, spanning all four focal seats and six rival orders. The stronger ordinary panel consisted of the exact incumbent, Graph Imitation and Frozen Planning. Neither public arm improved ordinary wins over the corresponding own-only arm, and the best public result was only one ordinary win above the incumbent. No formal promotion panel opened.

Independent audit at seed 27153500 used 192 exact anchor games (96 ordinary and 96 strict), with 575 eligible menus, limited to the first such menu per seat-turn. The simulator's next-card type was recorded only as an audit outcome, never passed to policies. Public-plus-own counts improved all-type log loss from 1.30628 to 1.22667 and Brier score from .66140 to .64981 vs own-only, but ordinary contextual utility MSE worsened from .09156 to .09415. At weight 9, public and own-only choices differed at only eight menus (two ordinary, six strict). This does not establish an improvement in win rate. Do not carry this purchase overlay forward on the basis of classification accuracy.

Staged native Play completed 16 four-player games across all human seats with legal actions and private opponent hands. The 1,150-byte weight-4 public model differed from the own-only arm at one of 675 broadly matched main-phase menus. Full suite: 944 tests, one skip. No Pages or live-runtime change.
