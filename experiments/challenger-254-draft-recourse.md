# Challenger 254: revise the snake draft after one rival deviation

**Rejected at fit.** Robust Evolution 70 projects intervening picks under three broad rival styles, then estimates its best return settlement. This experiment asks whether the first placement improves by accounting for a plausible alternative rival pick and allowing the rest of the draft to respond to it. It edits only the first settlement for seats with intervening rivals, keeps close to the incumbent's unadjusted rank, and leaves the second settlement and all later actions to the incumbent logic.

The two arms use the same original forecast, styles and alternative (the next rival's runner-up legal site). The static arm masks the runner-up's neighborhood from the original return menu. The dynamic arm instead replaces the projected rival pick and reruns all the ensuing rival selections, which may reopen old slots as well as close new ones. Static is a deliberately pessimistic approximation: there is no claim that the extra blocked vertices represent another player or another pick.

| Profile | Ordinary wins / 216 | Strict wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 87 | 41 |
| Weight 0.8 static | 87 | 41 |
| Weight 0.8 dynamic | 82 | 40 |
| Weight 2.2 static | 86 | 40 |
| Weight 2.2 dynamic | 82 | 39 |

All 1,680 natural games finished, with four focal seats and six opponent orders. The exact incumbent, Graph Imitation, and Frozen Planning were real rivals in the ordinary panel. Neither dynamic arm beat its matched static control or the incumbent. No formal promotion panel opened.

Fresh draft replay at seed 27353500 covered 288 board-seat schedules; 216 had intervening opponents. Weight 2.2 static changed 13 first placements and dynamic changed 54, with 55 differences between the arms. The unchanged-first-pick forecast error against observed best return-pair value was .19444 for nominal, .19725 with a static-shock mixture, and .19232 with a dynamic-shock mixture. The mixture assigns 35% weight to the hypothetical deviation and is diagnostic, not a fitted probability. Relative to the incumbent, the dynamic arm's average actual selected return-pair value increased by .0343 ordinary and fell by .0217 strict. The small forecast improvement and draft behavior changes did not translate into more wins.

Staged native Play completed 16 games across all human seats, with opponents' hands hidden and legal actions. The 1,156-byte weight-0.8 diagnostic model differed from the static control at 1 of 12 eligible first picks. Full suite: 952 tests, one skip. No site or live-runtime change.
