# Challenger 346: Robber placement and a rival’s next recipe

Keep the same legal theft victim and compare the incumbent’s placement, visible-leader production suppression, and a forecast of whether that leader could fund a city, settlement, development card or road on a frozen public roll. The third proposal uses up to 16 hands from the bot’s ordinary tracker, retaining at least 55% probability mass. If the leader is the victim, integrate over losing one uniformly sampled card from each possible hand. Project legality comes from the visible board and piece availability; the forecast accounts for finite public bank supply. It does not model another robber move, later trades, or all rolls before the leader’s next turn. True rival hands and actual theft are not features. The exact first stolen resource is matched across branches.

There were 1,152 complete incumbent sources over 72 fit and 72 disjoint hold boards, all seats and six opponent orders, with ordinary and conservative trading. Freeze 72 fit and 48 held menus with four matched future streams, producing 1,072 distinct branches on 480 futures after reusing identical literal placements. Both rankers use paired terminal outcomes; the second subtracts 0.12 per city or settlement the visible leader actually builds through the focal player's next turn (including one leader turn).

| Arm | Ordinary wins / 96 | Conservative wins / 96 | Ordinary leader builds | Conservative leader builds |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 48 | 34 | 24 | 11 |
| Visible-leader production block | 43 | 34 | 23 | 9 |
| Recipe forecast | 45 | 35 | 21 | 10 |
| Terminal ranker | 48 | 34 | 24 | 11 |
| Terminal plus build denial | 48 | 34 | 24 | 11 |

The earlier nominal edge for visible-leader production blocking did not replicate. The recipe forecast cut three leader builds in ordinary games but also lost three terminal wins. The denial head changed one ordinary decision and none against conservative traders; the terminal head changed one in each regime. Neither qualified for full-game testing. These are single-decision continuations, not full-policy win rates. No release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_same_victim_recipe_forecast --output experiments/challengers/346/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_same_victim_recipe_forecast experiments/challengers/346/paired.json --output experiments/challengers/346/audit.json
```
