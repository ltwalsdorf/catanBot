# Challenger 299: a board-conditioned policy library

Local action interventions have not qualified. This diagnostic learns whether
different complete published planners are stronger on different boards, without
changing their legal actions, opening, proof logic or trade rules.

Each position is a known board and focal seat before setup. Play one complete
matched game with each of Robust Evolution 70, Winning Offer 55, Trade Defense
36, and Snake Draft 11 as the focal policy. Rivals are always the pinned live
incumbent, Graph Imitation and Frozen Planning, rotated through all six orders;
separate conservative-trader versions of those rival policies are used for the
strict games. All policies use the same board, seats, and seeded dice tapes.
Opponent hidden cards, future outcomes and seed IDs are not selector features.

Fit one ridge head per regime from 108 boards and all four seats in each
regime. The input is public pregame pips, variety of good sites, production
balance, coastal strength, port alignment and seat. Outputs are paired terminal
win differences from the incumbent. Keep the incumbent unless both heads
predict at least 1.5 percentage points of improvement; among eligible switches,
select the highest lower-head prediction. Freeze the fit, default and fixed
best before evaluating on 108 untouched ordinary and 48 strict boards.
Report the hindsight upper bound as a diagnostic, never as achieved results.
A selector must show actual win gains over exact incumbent and the fixed best.
Normal mirror and strong gates remain unchanged.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_board_policy --workers 7 --output \
  experiments/challengers/299/challenger-299-board-policy.json
```

## Outcome

Played 3,456 complete training games and 2,496 complete held games.
Ordinary: the selector won 180/432, incumbent 178/432, training-selected
best fixed policy (Winning Offer 55) 172/432. The +0.46-point paired gain
over incumbent missed screening. Strict: selector 66/192, incumbent
73/192, Winning Offer 55 72/192. No prospective release validation.
Hindsight best among all four policies was 241/432 ordinary and 112/192
strict; these figures select after seeing actual wins, so they are not
achieved performance or proof of stable board specialization.

Verified data hashes, clean board splits, sealed coefficient refit and
balanced orders. Full suite: 1,073 tests, one skipped. Raw SHA-256:
`09f0e4a978d35f3d73edfb3a955d4a7def9249c8776dd419d5eca16222535f8f`.
