# Challenger 297: rank funded alternatives at equal intervention propensity

Challenger 296 often ended a turn instead of spending; the learned actor
also intervened less often than the uniform control. This pilot isolates
choice among funded alternatives instead of adjusting the intervention rate.

- Keep the exact incumbent for End, trading, other phases, same-turn win
  proofs and late public score guards. Candidate and alternatives must
  be legal, payable city, settlement, development purchase, road or bank
  actions selected from the same capped public menu. Require at least two
  nonanchor alternatives after removing End. At most one menu per focal turn.
- Both the uniform and learned actor use the same fixed 20% intervention coin
  conditional on eligibility. A separate shared quantile selects the
  alternative. Training accumulates a categorical gradient only if an
  alternative is executed. The incumbent never samples. Equal propensity at
  matched menus does not guarantee equal counts when games diverge.
- Fit on 144 boards per regime, four seats and balanced six opponent orders.
  Keep the existing episode-level centered terminal-win gradient, feature
  subset, diagonal ridge and bounded one-step update. Freeze before held
  games: 108 ordinary and 48 strict boards, same dice/board/seat/opponents
  across all three arms. Only actual held win improvement can qualify.
  A tie or small gain over uniform exploration will not replace the live model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_paid_episode --workers 7 --output \
  experiments/challengers/297/challenger-297-paid-episode.json
```

## Outcome

Fit 1,152 games with 2,341 eligible menus and 442 paid alternatives sampled.
Both learned and uniform actors won 174/432 ordinary and 67/192 strict
games. The exact incumbent won 179 and 68, respectively. Both actors made
175 paid substitutions in ordinary games and 68 in strict games. Removing
early endings and sharing a fixed intervention coin did not produce a
winning learner in this pilot. No release was attempted.

Verified 3,024 terminal episodes, funded-only actions, board-disjoint
results and a training-only coefficient refit. Full suite: 1,069 tests,
one skipped. Raw SHA-256:
`05c76e073d526dac64dd0bbd808d240d0a083c5636fe18a76ed13e587d191efb`.
