# Challenger 260: should earlier confirmed deals set the price of premium offers?

**Rejected at fit.** The bot reranks inherited one-for-two and one-for-three opening offers using public evidence of what a recipient actually paid in other players' trades. An opening quote counts as closed only if its literal terms and recipient appear in a confirmed transfer. A counter, unconfirmed acceptance, or another recipient filling a broadcast does not count. Both arms require four recent observations including at least one premium quote for the recipient. Pooled uses all observed outcomes; recent adds a 24-turn adjustment shrunk toward the pooled estimate. Neither generates new terms, changes replies, or uses hidden hands. This is an estimate of witnessed exact closure, not a conditional acceptance probability for a particular future quote.

| Profile | Ordinary wins / 216 | Strict wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 80 | 39 |
| Weight 0.7 pooled | 80 | 39 |
| Weight 0.7 recent | 80 | 39 |
| Weight 1.5 pooled | 81 | 39 |
| Weight 1.5 recent | 80 | 38 |

All 1,680 games finished on natural dice, with four focal seats and six rival orders. The ordinary panel included the exact incumbent, Graph Imitation and Frozen Planning. Recent results did not beat the pooled comparison or incumbent. No promotion panels opened.

Fresh audit at seed 27953500: 144 anchor games, 4,281 broad offer menus, 84 supported. At weight 1.5 both modified 19 choices, differing from each other four times. In 17 selected eight-turn replays, incumbent/pooled/recent gave 13/13/11 completed trades, 4/5/3 own-made premiums, and +7/+8/+5 net cards. The recent estimate did not translate into more completed trades or more wins; the pooled arm's single extra fit win likewise does not support release.

Staged native Play completed 16 games across all human seats with legal actions and private rival hands. The 1,152-byte diagnostic differed from pooled at 0 of 491 broadly matched menus. Full suite: 972 tests, one skip. No change to the public site or runtime.
