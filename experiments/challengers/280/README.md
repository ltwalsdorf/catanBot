# Challenger 280: price the next paying roll

Rerank legal economic moves in the middle game using the hand, buildings, bank and road network that each move would leave behind. Compare immediate recipe readiness with the average readiness after one normal roll, including bank capacity. The risk variant also prices retaining a build recipe after a seven. A development purchase spends its real recipe but gets only a flat option credit, never an imagined card draw. Moves already chosen to earn a point stay within the point-building class; certified wins and player trade logic are untouched.

| Profile | Ordinary fit wins / 216 | Strict fit wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 90 | 42 |
| Immediate cashflow control | 82 | 46 |
| Expected roll | 87 | 47 |
| Expected roll with discard risk | 87 | 47 |

All 1,344 fit games completed. Neither forecast advanced. The disjoint audit was more promising, but not a release gate: the expected-roll diagnostic won 33/96 ordinary and 36/96 strict, versus 29/96 and 32/96 for the incumbent and 29/96 and 33/96 for the immediate control. It made 111 ordinary and 145 strict direct reranks. These data don't replace the prespecified fit gate or justify publication.

Reproduce from the root: `python -m training train_cashflow --workers 7 --output experiments/challengers/280/challenger-280-cashflow.json`
