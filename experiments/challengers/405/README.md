# Challenger 405: executed two-action build packages

When no point is already affordable, check whether a legal road or bank trade unlocks a specific settlement or city in the current turn. The intervention cannot remove a road award, replace an immediately funded point, or interrupt an incumbent winning sequence. Compare acting normally, making the same first move and letting the incumbent replan, or committing to both legal moves. Candidate play can intervene repeatedly within 20 global turns of its first shared opportunity. The learned selector chooses a policy once, using that shared public state.

48 fitting and 72 disjoint held boards with all seat rotations and six opponent orders in ordinary and conservative trading. Three matched policies, 2,880 completed games.

| Held style | Incumbent | First move only | Commit | Learned |
| --- | ---: | ---: | ---: | ---: |
| Ordinary, 288 games | 130 | 134 | 135 | 131 |
| Conservative, 288 games | 107 | 105 | 111 | 106 |

The commitment arm completed all 141 ordinary and 105 conservative scheduled packages. This includes packages the incumbent would have executed naturally; actual actions were changed in 28 and 24 games. The fixed commitment arm gained 1.74 and 1.39 percentage points over the incumbent; the latter missed the 1.5-point floor, and the arm had lost four conservative wins during fitting. The trained selector did not beat fixed commitment or the upper shuffled comparison in either held lineup. This is not a release result.

`OPENBLAS_NUM_THREADS=1 python -m training train_executed_build_package --output experiments/challengers/405/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_executed_build_package experiments/challengers/405/paired.json`
