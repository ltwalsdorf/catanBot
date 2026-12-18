# Challenger 335: substitute a payment card or ask for one extra?

**Archived, not released.** The ranker rewarded extra cards only when a trade actually closed, but it won 57/144 versus the unchanged champion's 64/144 ordinary and 45/144 versus 47/144 conservative. The terminal-only ranker scored 56/144 and 47/144. Neither advanced to a full-game screen.

We collected one-for-one offers on 672 real champion trajectories, with 42 fitting boards and 42 distinct held-out boards. For each menu, we compared the actual champion response, a neutral counter requesting a different resource, and an exact targeted premium that requested that same different resource plus the original payment. The offered good and recipient stayed fixed. The proposal stage used only public state, the shown offer, the focal hand and a tracker-based affordability estimate, not the maker's true hand. Source positions and continuation futures balanced seats and opponent orders. The 96 fit and 72 held menus produced 2,016 complete branches on 672 matched futures.

| Held opponents | Response | Exact terms closed (36 distinct menus) | Terminal wins (144 matched futures) |
| --- | --- | ---: | ---: |
| Ordinary | Incumbent | 19 | 64 |
| Ordinary | Neutral substitution | 21 | 49 |
| Ordinary | Premium | 17 | 55 |
| Conservative | Incumbent | 12 | 47 |
| Conservative | Neutral substitution | 17 | 52 |
| Conservative | Premium | 0 | 45 |

Conservative rivals are explicitly forbidden from accepting a net card loss; zero premium closures is a guardrail check, not an estimate of willingness to pay among other opponents. A confirmed exact trade is not the same as an accepted quote or any later trade. The archive tracks the initial reply separately from exact confirmation and counts subsequent same-turn builds by the offer maker whether or not the cards enabled them. The terminal outcomes are continuations after one response, not win rates of prospective policies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_substitute_counter_rank --output experiments/challengers/335/paired.json
python -m training audit_substitute_counter_rank experiments/challengers/335/paired.json --output experiments/challengers/335/audit.json
```
