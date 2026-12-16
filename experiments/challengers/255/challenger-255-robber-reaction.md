# Challenger 255: does recent robber targeting improve the choice of victim?

**Rejected at fit.** Adjust only the victim on the incumbent's chosen tile. The history arm compares a rival's observed likelihood of stealing from the focal seat on their next robber move after a recent theft by the focal seat, versus other moves. A recent theft episode expires after 12 turns or the victim's first subsequent robber move. A no-victim move is a non-hit. The estimate uses only the public robber and victim events, smooths each rival's small sample with the other opponents, and never observes a stolen card type or a hidden inventory. The fixed arm uses the same evidence hurdle and legal menu but only a generic correction in proportion to the rival's calm targeting tendency. These timings capture association, not an assumption of deliberate retaliation.

| Profile | Ordinary wins / 216 | Strict wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 93 | 45 |
| Weight 4 fixed | 92 | 46 |
| Weight 4 history | 91 | 47 |
| Weight 10 fixed | 90 | 46 |
| Weight 10 history | 91 | 46 |

All 1,680 games completed with natural dice, four focal seat rotations, and six rival orders. The exact incumbent, Graph Imitation and Frozen Planning were real rivals in the ordinary panel. The history arms lost two ordinary games to the incumbent, so no formal promotion panel opened.

The fresh audit at seed 27453500 used 144 exact incumbent trajectories, 72 ordinary and 72 strict. Raw targeting was 189/397 after recent theft versus 724/2,059 otherwise; that is not adjusted for board features, focal strength, or future availability as a victim. Across 887 supported predictions, the Brier score moved from .22253 to .21976 with history, but worsened in strict games alone (.21613 to .21829). Weight 10 changed 35 decisions vs 14 for fixed among 128 supported same-tile menus, yielding 47 matched-arm differences. The 27 selected 12-turn replays recorded 20/22/20 theft losses for incumbent/fixed/history, including 8/7/6 from the initial victim. Ordinary replays favored history and strict replays did not. Neither this selected audit nor better pooled predictions justify releasing the victim policy.

Staged native Play completed 16 games across all human seats with legal actions and hidden rival hands. The 1,153-byte weight-4 diagnostic differed from the fixed arm at 7 of 74 broadly matched robber menus. Full suite: 956 tests, one skip. No changes to the live site or runtime.
