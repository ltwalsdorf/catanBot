# Challenger 399: economy routing after the first paid point

After the focal player builds their first city or settlement during the regular game, choose between incumbent play, city reserves, and settlement expansion. Each arm starts with the same incumbent decisions up to that build. The router uses the visible score race, own hand and public economy at the next main action, and can make at most one legal replacement per own turn over a 16-global-turn window. Keep already-funded points, winning sequences, open trades, and development-card moves. Games without a trigger keep the incumbent.

Learn paired terminal win differences on 48 boards and evaluate on 72 new boards, with four seat rotations, six opponent orders, and ordinary and conservative traders (2,880 complete games total). Compare against fixed arms, a fit-selected constant, and 64 assignments shuffled within style, seat and opponent order while preserving arm frequencies and eligibility.

| Held games | Incumbent | City | Settlement | Learned | Shuffled mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, 288 | 125 | 119 | 122 | 118 | 123.98 |
| Conservative, 288 | 103 | 105 | 92 | 99 | 100.03 |

The learned router edited 75/76 held games but did not reproduce its fitting lift (+4/+11 games). Its board-cluster 95% intervals for win rate differences were −5.90 to +0.69 percentage points in ordinary games and −4.51 to +1.74 under conservative trading. Neither lineup cleared the 1.5-point preliminary gate. No release.

`OPENBLAS_NUM_THREADS=1 python -m training train_midgame_economy_router --output experiments/challengers/399/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_midgame_economy_router experiments/challengers/399/paired.json`
