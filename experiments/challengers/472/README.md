# 472: Post-roll Knight timing

Can a small decision ranker improve the choice between playing an available
Knight now and ending the turn? This paired diagnostic compares the exact
natural choice with its one legal counterpart. Only post-roll menus at 4–8
public points qualify. A Knight that changes Largest Army or a protected
winning line is excluded.

The base head sees score, hand size, the Army race, whether the incumbent's
robber continuation would steal, and change in raw blocked public production.
The extended head also sees the fraction of each player's production of
each resource blocked, moderated by that player's public port rate and the
rivals' public score. The preview stops before theft, so it neither samples
its result nor uses hidden hands to score either action.

Both heads fit board-disjoint matched terminal continuations with equal
weight per menu. The holdout includes an equal-edit base comparator and
an unchanged natural choice. A three-lap structural point measurement is a
secondary diagnostic. A position is censored if either branch ends before
the observation without observing a structural gain.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_postroll_knight_scarcity --output experiments/challengers/472/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_postroll_knight_scarcity --input experiments/challengers/472/paired.json --output experiments/challengers/472/audit.json
```

Only a qualifying outcome would justify a separate prospective validation.
These continuation outcomes are not full-game win rates.

## Result

The census found menus on 57 ordinary and 55 strict fitting boards, and
54 ordinary and 57 strict held boards, out of 72 boards in each fold.
Eight matched tapes per menu: 14 fitting and 12 held menus per lineup,
832 terminal branches total. Held wins out of 96 paired continuations:

| Lineup | Natural | Always alternate | Base | Equal-edit base | Scarcity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 39 | 41 | 36 | 36 | 41 |
| Strict | 24 | 25 | 24 | 25 | 25 |

The scarcity head changed only two ordinary and three strict menus,
did not beat the always-alternate control, and lost one ordinary win
in the second tape half. The diagnostic gate did not advance this study.
No full-game win-rate claim or release. The audit replayed four complete
menus and matched the archived fit and tallies. The suite ran 1,539 tests,
one skipped.
