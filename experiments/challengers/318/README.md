# Challenger 318: shared public afterstate menu census

This is the data-collection stage of a multi-action ranker, not a released bot, a trained set of weights, or a win-rate comparison. No terminal labels were opened in this step.

## Design

- Replay actual Robust Evolution 70 decisions on separate fitting and holdout boards against one exact copy of the incumbent, Graph Imitation, and Frozen Planning. Both opponent trading regimes receive the same four seat rotations and six order rotations.
- At a legal post-roll economic move, retain the exact incumbent action and one candidate per distinct alternative family: point build (city or settlement), road, development-card purchase, bank/port trade, or end turn. The candidate from each family is the legal move the incumbent scores highest. Purely domestic negotiations are not part of this census.
- Do not replace an action from a guaranteed-win queue, trade prompt, development-card execution, or late visible closeout. This is a deliberately restricted decision population at scores 3–7, not a census of every possible Catan action.
- Store the same public source/afterstate feature schema for every candidate. It includes actual resource payments, city/settlement/road/buy legality and remaining recipe gaps, new funded projects, production, connected settlement sites, road sites, port rates, and the incumbent score gap. Buying pays the known cost without looking at the card drawn; ending leaves the immediate economic state unchanged and does not claim the remaining builds are available this turn.
- Before opening outcomes, retain one stable hash-sampled menu per trajectory, stratified by alternative family, score band, and trading regime. Round-robin quotas favor scarce cells, distribute boards/seats/orders, and leave unsupported slots empty. Candidate order and matched future keys are frozen, and every selected decision is independently replayed from its seed and validated by the actual simulator.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training collect_public_afterstate_menus --output experiments/challengers/318/census.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_public_afterstate_menus experiments/challengers/318/census.json experiments/challengers/318/audit.json
```

The compressed census records one outcome-free candidate per eligible family/band slot per source trajectory. The menu manifest contains the exact chosen decisions and validated action vectors. Its planned tape keys are not observations of later dice or wins. Keep the folds separate if using these artifacts for fitting; never use the holdout outcomes to select a training configuration.

## Coverage

From 576 balanced trajectories, the frozen fitting manifest contains 160 menus with 372 alternatives; the untouched holdout manifest contains 128 menus with 292 alternatives. Every road, development purchase, bank/port and end-turn stratum filled its quota (10 fitting and 8 held, for each score band and trading regime). There were no point-build alternatives in the eligible contrast census: the incumbent point build appears as the anchor instead, in 85 fitting menus and 64 holdout menus. It would be incorrect to use this data to claim a ranker can identify when to choose a point build the incumbent missed. Likewise, straight physical afterstate deltas for End are all zero by design, but the retained cards, board position and alternatives vary.

The complete six-tape plan would require 5,712 terminal simulations. Future batches may use a smaller predetermined quota but must retain full menus, pair the random futures within each menu, and freeze the fit before opening held labels. Nothing in this archive changed the live incumbent, settings or website.
