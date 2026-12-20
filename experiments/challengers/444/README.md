# Ch444: Three-way preference learning from discordant tapes

At a protected midgame decision, compare the incumbent's natural paid move, a legal paid move from a different family, and ending the turn. Take the first eligible opportunity per trajectory, nominate the paid alternative by incumbent score on the acting player's view, and balance chosen menus across move family, focal seat and rival order. Both trading styles use Robust Evolution 70, Graph Imitation and Frozen Planning as actual opponents.

Both compact models see the same oriented differences across all three pairs and the same common-chance terminal branches. Ridge fits win-rate differences. Pairwise logistic fits which choice won on the tapes that separated a pair, without increasing the weight of rare disagreements; identical outcomes give no directional vote. The models have shared action utilities across the whole menu. The equal-edit ridge control makes the same number of edits as logistic in each trading style. Also compare keeping the natural move, always choosing the other paid move, and always ending, on the same menus.

Only the fit partition sets model coefficients and feature scales. Held menus and dice are disjoint; the archive records support, selection, exact action order and both tape-half scores. These are conditional continuation labels, not whole-game policy evaluations. A positive gate queues a new full-game check; it does not release a model.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_choice_tape_rank --output experiments/challengers/444/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_choice_tape_rank --input experiments/challengers/444/paired.json --output experiments/challengers/444/audit.json
```

## Result

Fit and held coverage each reached 60 independent boards per trading style. The selected dataset contains 40 fitting and 32 held menus, with 1,488 terminal continuations total. The paid families represented in the selected menus are roads, development purchases and maritime exchanges.

| Held policy | Ordinary wins / 128 | Conservative wins / 128 |
|---|---:|---:|
| Natural | 73 | 50 |
| Always other paid move | 71 | 52 |
| Always wait | 75 | 45 |
| Ridge | 72 | 50 |
| Equal-edit ridge | 74 | 48 |
| Pairwise logistic | 78 | 49 |

Compared with equal-edit ridge, logistic chose differently on six ordinary and two conservative menus. The ordinary improvement did not extend to conservative trading. No full-game comparison was queued and no model was released.
