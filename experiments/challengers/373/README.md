# Challenger 373: original quote, redirected quote, and economic alternative

Fresh exact-incumbent trajectories from 48 fitting and 48 held boards, four
seats and both trading regimes. This is a controlled comparison of the
incumbent's real directed offer, the same offer at another recipient, and one
legal incumbent-scored paid action or End instead. All arms preserve the
post-decision policy memory and match future dice, shuffled remaining deck,
and theft randomness. There is no forced acceptance. Already-funded point
moves and guaranteed wins are protected. Recipient readiness is the bot's
public belief about the rival's hand, not true hidden cards.

A ridge ranker used 64 fitting menus with three tapes, compared with a matched
direction/regime model. The ranker was frozen before 48 held menus with five
tapes. In all, 1,296 terminal continuations were played.

| Held panel | Original | Redirect | No quote | Direction baseline | Context ranker |
|---|---:|---:|---:|---:|---:|
| Ordinary, 120 per arm | 44 | 50 | 47 | 41 | 39 |
| Conservative, 120 per arm | 45 | 43 | 36 | 43 | 41 |

Redirecting beat the no-quote arm by 3 and 7 wins, but the corresponding
paired board intervals both include zero. The original quote confirmed on
three source menus in each held regime versus one when redirected; builds fell
from 35 to 25 and 40 to 30 over the held continuation tapes. The ranker lost
ground to the incumbent and baseline in both regimes, despite fitting gains.
No prospective screen or release.

Audit reproduced menu selection and model fit. 1,293 tests ran with one skip.

`python -m training train_quote_three_way_rank --output experiments/challengers/373/paired.json`  
`python -m training audit_quote_three_way_rank experiments/challengers/373/paired.json`
