# Ch497: Public scoreboard pressure and legal alternatives

Audit naturally played incumbent games against the current strong ordinary and conservative lineups. At the incumbent's own post-roll main actions, record the first qualifying choice per pressure band and ordered action-family pair. The focal policy has 5–8 points, the highest visible rival has 7, 8 or 9, and the score gap is either at most one or at least two points. Compare real legal city, settlement, road, buy, bank, and end actions. The alternate is the highest-scoring legal action of its type, within eight incumbent score units, with a different simulated afterstate signature. Locked or certified winning lines and modeled immediate wins are excluded.

Each block spans 96 fresh boards × four seats × two lineups, with all six opponent orders. Discovery starts at seed 51647000 and replication at 51649000. For each first menu, tabulate whether the incumbent ultimately lost and whether that loss occurred within four turn increments. Those labels are retrospective diagnostics. They are neither legal-action features nor evidence that changing the move could have prevented the loss.

Choose up to eight later-game sampling cells from the discovery block only, requiring at least 12 distinct boards per lineup and ranking by the smaller urgent-loss board count across lineups. The replication block measures coverage of the same cells without changing their order or tuning the thresholds. The underlying source games do not compare different focal policies. No candidate can advance or ship from this audit alone.

```sh
python -m training census_score_pressure_menus --output experiments/challengers/497/paired.json
python -m training census_score_pressure_menus --output experiments/challengers/497/paired.json --audit
```

## Result

All eight discovery nominations retained at least 12 distinct replication boards per lineup. The leading discovery cell was bank trade versus end turn when the rival had at least eight visible points and the focal player was tied, ahead, or one point behind. It appeared in 53 ordinary and 58 conservative replication games, across 38 and 45 distinct boards. The incumbent lost within four turn increments in 11 of the 53 and 17 of the 58, respectively. These are frequencies under unchanged play, not counterfactual move effects. No paired terminal labels, model fit, or release.
