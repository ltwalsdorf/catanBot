# Challenger 305: same-position trade crossover

A diagnostic on the outcome-ranker pipeline, not a playing checkpoint. It tests whether changing rival trade behavior changes the one-move advantage at an identical sampled position. Challenger 304 compared differently reached ordinary and conservative positions; that result alone could not separate trade behavior from which positions occurred.

## Protocol

36 fresh boards beginning at 32447000, with all four focal seats and six orders of the incumbent, Graph Imitation, and Frozen Planning. Each board-seat has one ordinary and one conservative source trajectory. The original goal-conditioned proposal menu, incumbent first move and legal alternative are frozen at the first eligible position; the incumbents' guaranteed wins and offers are not overridden. Four matched future dice, development-deck, and theft tapes are crossed with both first moves and both **future** trade regimes at that position. No actor observation or previous decision history is reset. All rivals keep their exact actor state and differ only in whether the existing conservative-response wrapper is applied after the branch. The focal policy is always the exact incumbent after the first move. Tests check that observer bindings follow the wrappers and original histories are retained.

The four early movement and trading metrics whose machine keys end with `first_lap` are measured over the same initial **eight global turns**, including the current one. Trade rejections and cancellations are counted when the pending exchange involves the focal seat. These are counts, not causal mediation estimates. The crossover estimates trade-rule interaction on the sampled positions, not performance of a prospective full-game policy.

Replay:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training diagnose_project_trade_crossover --output experiments/challengers/305/trade-crossover.json
OPENBLAS_NUM_THREADS=1 python -m training audit_project_trade_crossover experiments/challengers/305/trade-crossover.json experiments/challengers/305/trade-crossover.audit.json
```

## Result

**Archived. No release.** 288 source trajectories yielded 122 matched positions, 61 from each source regime, and 1,952 complete continuations.

| Source history | Future trade regime | Continuations per first move | Incumbent wins | Project wins | Difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Ordinary | 244 | 110 | 116 | +6 |
| Ordinary | Conservative | 244 | 112 | 104 | −8 |
| Conservative | Ordinary | 244 | 92 | 89 | −3 |
| Conservative | Conservative | 244 | 85 | 79 | −6 |

The stronger ordinary result did not replicate across the two independent sets of future tapes for conservative source positions. Across both histories, applying more conservative trading changed the relative value of the project move by −17/488 (−3.48 percentage points); the board-clustered 95% interval was −8.56 to +1.41 points. The interaction therefore does not establish that trading behavior caused the previous split. The project moves increased focal maritime trades by 108 (ordinary future) and 111 (conservative future), while reducing early cities and settlements by 50 and 55 respectively. The proxy appears to bring forward conversions more often than actual construction; those counts do not establish why games were won or lost.

No fit or threshold changes on these positions, no release benchmark, and no changes to the live champion or website. The audit reproduced the outcomes and verified the balanced design and matched allocation. Full suite: 1,088 tests, one skipped.
