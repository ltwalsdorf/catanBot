# Challenger 374: first-road draft pressure

Before the first road is played, forecast the rival settlements that can still
be placed before the focal player's second settlement. Three existing public
draft proxies estimate where a rival could block a short port or expansion
route. They do not choose actual game moves. A ridge ranker adds four forecast
loss features to a geometry-only baseline. Both use the same legal menus and
terminal labels. The bot and rivals play normally after the forced first road,
including the second settlement. Dice, future deck and theft randomness are
matched between alternative roads. Fitting and held boards are separate.

| Held panel, 144 continuations per policy | Incumbent | Geometry only | Draft pressure |
|---|---:|---:|---:|
| Ordinary wins | 62 | 60 | 61 |
| Conservative-trader wins | 57 | 51 | 53 |
| Ordinary early paid port settlements | 6 | 1 | 3 |
| Conservative early paid port settlements | 7 | 1 | 3 |

The pressure model edited seven of 48 menus in each held regime. It
improved over the geometry-only ranker but not over the playable incumbent.
The model therefore did not qualify for full-game validation. This is not a
test of always pointing outward. An early paid port settlement is one on a
port target in the first road's original short-route set by turn 24.

The audit reproduced the frozen model and held moves. 1,295 tests ran with
one skip. No model or site release.

`python -m training train_opening_road_draft_pressure --output experiments/challengers/374/paired.json`  
`python -m training audit_opening_road_draft_pressure experiments/challengers/374/paired.json`
