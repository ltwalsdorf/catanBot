# Challenger 238: settlement access after one rival build

**Decision: reject at fit; no release.** No change to the live champion, runtime or catalog.

The incumbent keeps deciding whether to pay for a road. The overlay only compares the location of that same paid road, below eight visible points, with no funded city or settlement, no proof queue or winning quote, and a maximum four-point drop in incumbent action score. The two best accessible settlement sites count at full and one-third weight. For each structurally legal rival settlement we remove the site and all its neighbors, then score the worst surviving portfolio. The threat filter uses a public count of at least three rival cards (not a claim of current affordability), remaining settlement pieces and existing roads. One rival placement can erase multiple destinations; the matched control removes only one threatened destination per scenario. The road cost and all other actions are identical.

| Profile | Ordinary wins / 216 | Strict wins / 120 |
| --- | ---: | ---: |
| Exact Robust Evolution 70 | 88 | 37 |
| Independent, weight 3 | 86 | 38 |
| Joint, weight 3 | 86 | 39 |
| Independent, weight 8 | 87 | 39 |
| Joint, weight 8 | 86 | 40 |

All 1,680 games finished. Four focal seats and six rival orders, natural dice, exact Robust Evolution 70 alongside Graph Imitation and Frozen Planning; strict rivals reject transfers costing them net cards. Neither overlay outperformed the exact incumbent on ordinary boards, and the joint variant never beat the matched ordinary control. No independent release gates were run. Raw rows are in the adjacent deterministic gzip.

Fresh activation audit: 96 complete incumbent source games at seed 25753500, 443 screened road menus; 308 reached the shared structural gate. Weight 8 edited 16 menus under independent loss and 18 under joint loss, differing on two menus. In 15 reservoir-selected one-lap counterfactuals, live/independent/joint lost 2/0/0 initially accessible sites to actual rival settlement builds, retained 13/19/20, and built 0/1/1 own settlements. The changed-menu subset is not a broad causal win-rate estimate, and the joint assumption added little beyond the simpler control.

Staged native Play checked the actual request API for 16 completed games, with legal moves, all four human positions and hidden opponent hands. Weight 3 used 1,149 model bytes and never differed from its independent control in 628 broadly screened native menus. Full Python suite: 897 tests, one skip.
