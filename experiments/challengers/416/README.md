# Challenger 416: settlement-frontier recovery on the next turn

The exact incumbent plays through a natural end-of-turn decision and the three rival turns. The first subsequent own main-phase decision is the only intervention window. An option is considered only when a rival built on, or adjacent to, a previously accessible settlement site and a currently legal paid road would restore access to some other buildable site. The road is selected by the best newly accessible site's public production, then the number of sites opened and incumbent move score. If no such road is legal, the score gap exceeds eight planner units, a winning move is guarded, or the incumbent already chooses the same road, there is no edit. The option is abandoned after the first eligible-in-time main decision rather than waiting for a better state. This is not a response to losing the Longest Road award and does not change the preceding move or commit the bot to a later settlement.

The census counts distinct qualifying games and boards, not just decision windows. At most one paired fork per natural source game and one per board per trading style is sampled. Exact Robust Evolution 70, Graph Imitation, and Frozen Planning are the opposing lineup; separately, the rivals trade conservatively. Both actions run to terminal outcomes on matching dice and sampled future randomness. A ridge head uses public scores, hand, lost and newly opened sites, rival access, and legal move features; the ordinary paired mean is the primary target and the repeat-sign head from Ch415 is diagnostic only. Fit and holdout seeds are disjoint. The prospective gate requires at least five primary edits and at least three wins over the better of the incumbent and always-restoring control in each trading style, with no reduction in either tape half. These matched positions do not substitute for untouched full games.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_lost_frontier_followup --output experiments/challengers/416/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_lost_frontier_followup --input experiments/challengers/416/paired.json --output experiments/challengers/416/audit.json
```

## Result

| Trading style | Source trajectories | Next-turn windows | Confirmed losses | Games with a different legal recovery road |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 432 | 3,594 | 155 | 2 |
| Conservative | 432 | 4,031 | 184 | 2 |

There was a different eligible road in only 2/432 games per style, on distinct boards. Ordinary proposals displaced two development-card purchases; conservative proposals displaced one road and one bank trade. Even turning every such game from a loss into a win would improve this sampled panel by at most 0.46 percentage points per style, without assuming this sample establishes a population bound. This is an eligibility result, not a causal win-rate estimate. The minimum was 12 independent boards per fit style. No outcome labels were generated, no model was fitted, and the holdout seeds remain untouched. No release or Pages changes. The full suite ran 1,403 tests with one skip.
