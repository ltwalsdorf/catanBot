# Ch487: Escape from a contested settlement frontier

When the natural paid road only exposes immediately contested settlement sites, look for an equal-cost road that exposes a different legal site outside the denial footprints of all public rival networks both now and after one board-legal rival road. Apply the placement distance rule to rival settlement sites, ignore unknown opponent hands and do not use realized future moves. Keep at least 4 pips, lose at most 2 pips against the natural route's best site, and use an incumbent score gap of at most 8. Skip existing legal city or settlement actions, winning lines, and absent settlement pieces.

On 84 fresh boards with all four focal seats, six balanced orders and exact incumbent/Graph/Frozen rivals (336 sources each market), the natural route exposed some site in 720 ordinary and 710 conservative decisions. All such newly exposed sites were directly contested in 131 and 127 decisions. A rival-one-road-safe equal-cost alternative existed in 44 and 39; 19 and 13 survived the quality and score filters. Selecting the first qualifying menu on each trajectory left 18 ordinary menus on **17 boards** and 13 conservative menus on **12 boards**. Conservative missed the predetermined 14-board floor. No outcome labels, fitted ranker, prospective comparison, or site change.

Run from repository root with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training census_contested_road_escape --output experiments/challengers/487/census.json
    python -m training census_contested_road_escape --output experiments/challengers/487/census.json --audit
