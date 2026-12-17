# Challenger 298: learn one opening placement from game wins

Each focal bot has one assigned opening-settlement decision, first or
return placement. Assignment alternates by seat and six-board block,
balancing phase against opponent order. At that decision, the actor keeps
the incumbent 65% of the time. The remaining 35% uses a separate quantile
to pick among three legal nonanchor candidates. The shortlist uses the
incumbent's static settlement score and, on return, the same pair-value
prior. No other placement, road or play action is changed.

The actor learns an alternative preference from complete-game wins, not
from agreement with the incumbent. Its public features summarize pips,
combined resource diversity, route balance, repeat roll numbers, port
proximity and fit, nearby rival settlements, and baseline site score.
Distance to port is a geometric proxy, not a promise of legal access.
The first and return placement feature heads are distinct. Fit one
regularized terminal policy-gradient update on 144 boards per regime and
four focal seats. Step 1.5, ridge 0.02, coefficient cap 0.45, residual logit
cap 0.8. Leave the focal six-board block out of its reward baseline.

Freeze before playing 108 ordinary and 48 conservative-trader held boards.
Compare the exact champion and a uniform actor with the same intervention
chance, paired dice and alternative quantile. Keep untouched data and the
unchanged release requirements.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_opening_episode --workers 7 --output \
  experiments/challengers/298/challenger-298-opening-episode.json
```

## Outcome

All 1,152 training episodes provided one eligible opening placement; 390
sampled a nonanchor option. On 432 ordinary games per arm, the learned
actor, uniform actor, and exact incumbent all won 190. In the strict panel
all three won 63 of 192. Both actors deviated on 151 ordinary and 56 strict
placements. Despite equal total wins, paired ordinary results differed
between the learned and uniform arms on some boards. The pilot did not
qualify for further release validation.

Verified 3,024 complete games, nonoverlapping development and test boards,
phase/seat/order balance, and coefficient reproduction from training alone.
Full suite: 1,070 tests, one skipped. Raw SHA-256:
`a115df03ba08264ac346b1cf53e449161a1163a624842609c89ab9ee0566800c`.
