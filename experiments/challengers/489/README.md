# Ch489: Road into a rival trail cut

Look for an exact paid road followed by an exact paid settlement, both feasible this turn, where the settlement cuts the longest-road holder or public point leader's trail. Require an equal-cost control that opens a different new site without cutting any rival, retain comparable pip quality and incumbent scores, and protect same-turn winning lines. Public board geometry and own resources only. The contrast differs from a settlement site that was already reachable at the start of the turn.

96 fresh boards (seed 50847000), four focal seats, balanced all six rival orders with Robust Evolution 70, Graph Imitation and Frozen Planning, 384 actual sources per market. Ordinary/conservative: 116/85 positions could pay for both actions; 58/42 had public cut geometry in an adjacent candidate site; 2/0 could legally reach and build on it with the two moves. Both ordinary cases cut a rival trail, but neither had a matched quality control. Zero eligible boards in either market, below the predeclared floor of 12. No labels, no fitted ranker, no full-game performance comparison or release.

Reproduce from the root with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training census_road_into_rival_cut --output experiments/challengers/489/census.json
    python -m training census_road_into_rival_cut --output experiments/challengers/489/census.json --audit
