# Ch499: Build a road now or wait in a close race

Start from naturally occurring main-phase decisions where the incumbent ends its turn despite a legal paid road. The focal policy has 5–8 points, a rival has 8–9 visible points, and the focal policy is at most one point behind. Exclude immediately legal city/settlement moves, protected wins and roads that win on the spot.

A nonwinning road qualifies if it earns the public longest-road award immediately, or if it opens a genuinely new settlement or longest-road path with a greater one-roll chance of reaching the target score than waiting. The target is one more own point or matching the rival, whichever is higher. The one-roll calculation keeps the current public board, robber and finite bank fixed and checks exact resource requirements. It is a proposal heuristic: it cannot anticipate real intervening plays, trades, robber moves or discards.

Use disjoint 72-board discovery and replication blocks starting at 51847000 and 51849000, each with four focal seats, all six rival orders, and both markets. Sample up to 12 distinct qualifying boards per market per block. Run both actions on four common tapes and let the incumbent resume afterward. Observe actual legal point-gaining actions at the first normal main decision of the next focal turn. Terminal branches before that checkpoint are not treated as comparable. These are reachability diagnostics only, not prospective wins or full policy comparisons.

```sh
python -m training census_pressure_road_projects --output experiments/challengers/499/paired.json
python -m training census_pressure_road_projects --output experiments/challengers/499/paired.json --audit
```

## Result

Across 1,152 source prefixes, 36 games had an eligible end-turn decision with at least one paid road. Of 417 road alternatives examined through the first qualifying menu, 18 changed the structural point paths and only three passed the immediate-or-funded guard, from two distinct games on two boards. Neither gave an immediate award. The only qualifying discovery case was ordinary and the only qualifying replication case was conservative. Across eight matched short tapes, seven reached the next main decision in both arms. The two paired cases cannot establish typical behavior. No model was fitted or released.
