# Ch449: Second-settlement funding resilience

Keep the first settlement and road fixed. At the exact second-settlement decision, from the incumbent's ten highest-score legal options, compare its natural site, the best nominal two-roll funding site, and the site that minimizes worst-case funding shortfall if any one productive hex is blocked. Start with resources actually granted by the candidate settlement. Score 80% expected missing cards for road plus settlement and 20% for a development card, with exact dice probabilities. The model does not move a robber: the one-hex loss is a proposal-time stress test using public geometry. It ignores trading, subsequent projects, and whether a complete funded recipe has a legal site.

Require three truly different choices and a meaningful difference in funding geometry. Reuse the natural draft prefix; execute only the branch settlement, and let the unchanged incumbent pick its next road and all later moves. Compare fixed choices, a ridge without the stress features, the full ridge, and an equal-edit nominal-feature control on common terminal chance. Distinct fit/held board seeds and both trading styles use the incumbent, Graph and Frozen as actual opponents. These are conditional continuations, not whole-game policy win rates.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_second_site_robber_resilience --output experiments/challengers/449/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_second_site_robber_resilience --input experiments/challengers/449/paired.json --output experiments/challengers/449/audit.json
```

## Result

The fitting census covered 60 boards and 240 natural setup prefixes in each trading style. The setup prefixes agree across the two styles because these trade settings do not take effect until after placement. Nominal and stress-tested proposals chose the same site on 223 of 240 prefixes, including 44 in which all three choices agreed. Of the remaining 17, five overlapped with the natural choice and two had differences below the declared floor; the 10 meaningful three-way menus came from 10 boards. This missed the 16-board fit floor in both styles.

The audit replayed two exact prefixes and independently reconstructed the coverage breakdown. The run stopped without fitting, without held-out outcomes, and without a release. It does not show that one placement scores better in full games.
