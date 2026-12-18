# Challenger 349: future trading rules change the value of some moves

This experiment captured 960 complete source games, on 60 fit and 60 disjoint held boards, with all seats, opponent orders, and both source trading regimes. Development-card purchase versus ending the turn and road building versus ending the turn were the strongest-covered pairs. The frozen sample comprised 64 fit and 48 held positions, with 1,792 terminal branches.

Each held menu was tested on four identical futures under each opponent trading rule. Of 192 held position/future pairs, 187 had an actual conservative veto in at least one action branch. The focal-win difference between actions changed in 66 of the 192 pairs. Across the four tapes per position, six menus had opposite net signs between continuation rules, all on conservative source prefixes. This is a conditional comparison on fixed positions, not a full-game estimate.

| Source → continuation | Incumbent | Always end | Cautious rank | Pooled rank |
| --- | ---: | ---: | ---: | ---: |
| Ordinary → ordinary | 41 | 39 | 41 | 42 |
| Ordinary → conservative | 37 | 41 | 38 | 43 |
| Conservative → ordinary | 38 | 40 | 37 | 37 |
| Conservative → conservative | 36 | 35 | 36 | 35 |

Each row represents 96 continuations per policy. The cautious ranker edited 4 of 24 ordinary-prefix and 6 of 24 conservative-prefix menus. It tied the incumbent overall and failed the prespecified per-cell gate. The pooled ranker's overall gain was concentrated in ordinary prefixes, and it lost one win in each conservative-prefix cell. No native full-game challenger and no release.

The audit verifies board disjointness, the frozen census and plan, common tape IDs, zero divergence in futures with no conservative veto, exact reconstruction of fit-only weights, and both test blocks. The repository suite ran 1,227 tests with one skip.
