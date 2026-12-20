# Challenger 453: Robber placement with bank rationing

A blocked hex changes both production and who has a claim on a resource. The usual gross-production comparison ignores cases where two players would otherwise receive nothing because the bank cannot pay both. Calculate exact dice pip-weighted claims and payouts with each possible robber tile, freezing current public stock. Compare only legal alternatives stealing from the same player as the natural move. This holds the source of stolen cards fixed and separates tile choice from choice of victim.

Preserve the incumbent's protected decisions. Compare natural, the highest incumbent-scoring alternative within the allowed set, and a distinct rationing nominee. The nominee needs at least six net merit units of improvement over both alternatives and at least six units attributable to the difference between gross and actual payouts. Each own payout pip is weighted 5; opposing leaders cost 3 and other rivals cost 1. The nominee cannot reduce its own net production by more than three pips against either reference. This describes a ranker's feature, not the actual future bank or robber duration.

Use incumbent, Graph Imitation, and Frozen Planning opponents, across four seats and all six orders, with both ordinary and conservative trading. Split fit and held boards; where coverage permits, use common future tapes for all three interventions and revert to the incumbent immediately after the edited move. Conditional continuations do not estimate whole-game policy strength.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_robber_bank_ration_rank --output experiments/challengers/453/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_robber_bank_ration_rank --input experiments/challengers/453/paired.json --output experiments/challengers/453/audit.json
```

## Result

Across 96 fresh boards and 768 natural source games, no distinct rationing nominee appeared in either trading style. The coverage gate stopped before fitting, labels or held boards; this is not a win-rate result. To locate the bottleneck, replayed all 96 source games on a systematic 12-board subset with two complete cycles of opponent orders. The audit saw 242 ordinary and 261 conservative focal robber decisions; 163 and 185, respectively, passed stage and victim eligibility. None of those had even one resource at four or fewer cards in the bank. This experiment does not measure how often payout restrictions matter in other phases or outside its eligibility window. Full suite: 1,492 tests, one skip, no failures.
