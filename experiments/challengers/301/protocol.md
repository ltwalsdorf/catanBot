# Challenger 301: choose whether to switch after observing the opening

Challenger 300 found weak repeatability from board geometry alone. This
pilot waits until a fixed early own turn so the choice can use the actual
economic position. Focal and incumbent rivals play with the exact released
Robust Evolution 70 until at least turn 12. At the focal player's first
eligible pre-roll decision, fork the identical observed state. Continue
with exact Robust or switch its planning parameters and derived weights
to exact Winning Offer 55 values. The two released models share other
configuration. No bot reconstruction, rewinding observations, changing
the opening or clearing an active guaranteed-win plan.

Within each branch pair, share the new dice tape, conditional remaining
development order and theft randomness. Take four matched future worlds
per state. Learn separate ordinary and conservative-trader heads from
48 board seeds per regime and all four focal seats. Features use only
production, own resources, public VP pace, port terms and seat. Use the
same ridge and both-head margin as the earlier policy selector. Test the
frozen selector, always-switch and exact incumbent on 24 disjoint boards
per regime, with paired results in two independent two-world halves.
Retain the fixed-best strategy as a control and report hindsight
repeatability separately. No tuning on held results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_warm_policy --workers 7 --output \
  experiments/challengers/301/challenger-301-warm-policy.json
```

## Outcome

Fitted on 3,072 continuations and audited on 1,536. Ordinary held winner
counts were 152/384 for the frozen context selector, 150 for exact
Robust, and 162 for always switching after the shared opening. The
selector underperformed the fixed best in both halves (−1, −9 wins).
In strict play all three won 130/384. The learned selector failed;
the fixed always-switch result (+12 wins ordinary, tie strict) is a
hypothesis for fresh prospective games, not evidence of release
qualification. The repeated worlds share opening histories.

Verified all 4,608 complete continuations, switch times, data hashes,
untouched boards, and exact coefficient and outcome replay.
Full suite: 1,076 tests, one skipped. Raw SHA-256:
`2195260deab13bdda833a7ff124e9127e207c975dbb10052b0b003b29d114a47`.
