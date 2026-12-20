# Challenger 433: did the last executed move change the right follow-up?

Some routes only make sense when the bot finishes what it just started. At real incumbent decisions, test whether knowing the immediately preceding economic action improves the choice between the natural move and a different legal move. The preceding action must be a road, settlement, city, or maritime exchange, actually played by the same bot without an intervening decision. A shift, trade offer, dev-card draw, or locked plan does not supply a prefix.

The possible follow-ups span both paid-versus-paid and paid-versus-wait choices. Use the same legal alternatives and continuation policies for every head. No hypothetical first move, promised income, future trade consent, or forced second build enters the comparison. The rankers see the same public current-state features; the history head additionally sees the exact previous action type and changes in hand, production, access, affordable project gaps, and port rates. A same-capacity placebo rotates previous-move features within the same training context. Fitting and selection never use an opponent's concealed cards. Guarded finishes and visible closeout states stay with the normal policy.

Separate fitting and held groups of 72 boards use all four focal seats and six balanced rival orders, in ordinary and conservative trading conditions against exact Robust Evolution 70, Graph Imitation, and Frozen Planning. Require coverage in both regimes for construction and exchange prefixes, crossed with paid and wait alternatives. Replay the same future chance for the incumbent and alternative following the actual prefix. This is a conditional fitting diagnostic, not a full-game win-rate benchmark.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_executed_prefix_rank --output experiments/challengers/433/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_executed_prefix_rank --input experiments/challengers/433/paired.json --output experiments/challengers/433/audit.json
```

## Result

There were 576 source trajectories per fold. All eight coverage cells supplied the required menus, yielding 64 fit and 48 held menus and 1,088 completed terminal continuations across both folds. Each held row counts wins on 144 matched future tapes; these are conditional forks, not complete fresh games from setup.

| Held lineup | Natural move | Always alternative | Plain ranker | Prefix ranker | Rotated prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 70 | 68 | 71 | 72 | 73 |
| Conservative | 54 | 47 | 55 | 54 | 54 |

The real prefix added small fitting gains, but changed just one decision relative to the plain ranker in each held lineup. It did not beat the rotated-prefix control against ordinary traders, or the plain ranker against conservative traders. It did not clear the diagnostic gate. No prospective performance comparison, release, or changes to Pages. Full suite: 1,442 tests, one skipped, no failures.
