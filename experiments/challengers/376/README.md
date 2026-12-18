# Challenger 376: do opening port forecasts transfer to alternative roads?

Frozen Ch375 forecasts were evaluated on 144 new boards, six balanced
opponent orders, and all four focal seats. Each legal first road was played
from the same original setup position, and opponents then made their
actual draft moves. The primary label isolates their settlements' effect
on route access before the focal player's second settlement. The fourth
seat has no intervening opponent moves and is excluded from scoring.

| Short port targets | Targets / blocked | Proximity Brier | Shadow Brier |
|---|---:|---:|---:|
| Incumbent roads | 406 / 94 | 0.1439 | 0.0947 |
| Alternative roads | 1,338 / 143 | 0.0838 | 0.0508 |

The paired board-level gain on alternative roads had a 95% interval of
+0.0215 to +0.0458. This shows the forecast transfers to counterfactual
opening roads in the simulator; it does not measure win rate.

To isolate the forecast from geometry, the decision probe required
distinct port targets with the same short distance, the same generic
versus specialized status, pip and opening-supply gaps no greater than
two, and no more than one lost short nonport site. An override also had
to predict a survival advantage over 0.15. The frozen shadow probe
changed nine of 432 scored opportunities on eight distinct boards.
Seven original targets were blocked versus none of the nine selected
alternatives. The proximity probe changed three and the models differed
on eight moves. Coverage fell below the preset 24-board and 12-disagreement
threshold, so no full-game win tests were launched. No model was published.

The audit reproduced selected moves and metrics; 1,300 tests ran with one skip.

`python -m training check_counterfactual_port_routes --output experiments/challengers/376/paired.json`  
`python -m training audit_counterfactual_port_routes experiments/challengers/376/paired.json`
