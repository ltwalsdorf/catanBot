# Challenger 354: pooling improved predictions, not wins

The reviewed corpus contains 192 comparable fit-only menus from five recent archives, with the first four natural paired terminal samples per menu. Both directions are stocked by the 48-menu latest-only control. All three rankers use identical public-state features and threshold. At evaluation, 672 new incumbent games supplied 72 held menus, 18 per move-direction/trading-style cell. Each legal pair was replayed on eight fresh shared IID futures, for 1,152 branches.

| Held opponents | Incumbent | Always end | Latest only | Pooled | Balanced pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 115 | 107 | 115 | 114 | 115 |
| Conservative | 79 | 78 | 77 | 76 | 76 |

Each row has 288 conditional continuations per arm. The primary pooled model edited five and ten menus, versus eleven and fourteen for latest-only. Squared prediction error on held effects improved from 0.04038 to 0.03438 in ordinary games and from 0.04057 to 0.03171 in conservative games, but the actual selection policy did not improve terminal wins. None qualified for a native full-game screen.

The independent audit reconstructed the fit-only corpus from pinned sources, verified original and fresh boards were disjoint, reproduced the three checkpoints and both tape blocks, and verified legal-menu coverage. The full suite ran 1,242 tests with one skip. No release or site change.
