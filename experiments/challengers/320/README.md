# Challenger 320: do different moves stay different?

Ch319's terminal comparisons often tied or reversed between two-future halves. This independent board-disjoint batch asks a narrower prerequisite question: do legal move substitutions materially change the focal player's position by the next turn, or do they mostly reorder economic actions?

## Experiment

The same literal incumbent and legal per-family menu format as Ch318 is replayed on fresh boards. Up to five fitting and four held menus per score-band × alternative-family × opponent-regime cell are drawn before labels. Source boards rotate all seats and six opponent orders with Robust Evolution 70, Graph Imitation, and Frozen Planning under ordinary and conservative trading. Each complete menu is replayed through four paired future keys.

Branches are observed just after the current turn exits and just before the focal player's next normal post-roll main decision. They stop there, or earlier if a game naturally ends. Such early endings are counted separately rather than treated as evidence of matching economic states. Focal snapshots include owned structures and road sites, the exact hand and known development cards, score known to the focal player, board-legal funded projects and counts of paid actions. “Material” means a difference in placed infrastructure, immediately funded board-legal project flags, or focal score. “Same focal economy” also requires identical focal hand and known development-card signatures. Neither metric proves equality of the full game, opposing hands, history, or bot memory. Equal paid-action counts likewise do not imply identical trades, build sites, or action order.

Two auxiliary models predict a material next-turn difference, not which choice is stronger. The matched control receives the two action families; the richer model adds the same observable anchor-relative context and afterstate representation as Ch319. Both are frozen after fitting and before the held checkpoint labels are opened. A constant fitted probability is reported as another control. These forecasts can motivate a sampling design for later terminal runs but cannot qualify a playing model.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_afterstate_persistence --output experiments/challengers/320/checkpoints.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_afterstate_persistence experiments/challengers/320/checkpoints.json experiments/challengers/320/audit.json
```

## Results

The replay audited 384 source trajectories, 80 fitting and 64 holdout menus, and 1,892 short branches. In held ordinary and conservative games, respectively, 288 and 248 paired comparisons survived to the next focal checkpoint. Of those, 258 (89.6%) and 194 (78.2%) still differed on the material metric. Paid-action counts at the first turn exit matched in only 20/296 ordinary and 36/268 conservative comparisons. Early natural endings censored eight ordinary and 20 conservative next-checkpoint pairs.

The context model outperformed the family-only probability forecast in ordinary Brier loss (0.0901 vs 0.1011) but lost against conservative traders (0.1739 vs 0.1596). The simple fitted constants scored 0.0953 and 0.1750. There is no stable case for using the richer model as a sample filter, and the common persistence of genuine economic differences means that simple early action reordering does not credibly explain most of Ch319's noisy terminal results. A durable difference is not necessarily a good difference. No terminal win model, prospective game validation, or public release.
