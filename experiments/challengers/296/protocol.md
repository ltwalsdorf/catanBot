# Challenger 296: learn from complete episodes

After the single-action rollout teachers failed, this pilot learns a small
legal-move actor from the final outcomes of games it actually played. It does
not reuse teacher labels, train on test games or search planner weights.

## Locked design

- In the first eligible post-roll economic menu per focal turn, sample a
  legal action from a categorical policy. The initial prior keeps the exact
  incumbent with 90% probability and distributes 10% uniformly across the
  remaining bounded menu. Skip pre-roll, trade actions, guaranteed wins and
  menus with any visible score of nine or more. Use the existing capped
  cross-family menu and public action features only; all other decisions
  remain under the incumbent. The actor's random quantile depends only on
  the episode key, seat and turn and does not affect the dice RNG.
- Train on 72 source boards per regime, four focal seats per board, all six
  permutations of current incumbent + Graph Imitation + Frozen Planning.
  Conservative-trader mode is separate and equally weighted. Terminal win
  is the only reward. Fit one likelihood-ratio update: sum chosen feature
  minus conditional expected feature over the game; multiply by win minus
  a regime/seat baseline computed on other six-board blocks. Scale by
  diagonal Fisher curvature plus fixed ridge 0.10, step 0.85, coefficient
  clip 0.45 and inference residual-logit cap 0.80. No test set fitting.
- Freeze the actor and test on untouched boards: 108 ordinary, 48 strict.
  Pair board, opponent order, seat and IID dice tapes across learned actor,
  exact incumbent and untrained actor at the same initial exploration prior.
  Learned and untrained actors also share action random quantiles on the
  same turn. The learned actor can change the overall deviation rate.
  Report complete prospective matches, both measured comparisons, chosen
  move counts and seat-balanced paired board intervals.
- This is a pilot. The ordinary screen needs at least 1.5 percentage points
  against the exact incumbent before considering locked mirror and final
  strong-panel validation. A result that merely beats random exploration
  or predicts better is not a release. Do not alter the existing live
  policy, results or play roster for an unqualified model.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_episode_rank --workers 7 --output \
  experiments/challengers/296/challenger-296-episodic-rank.json
```

## Outcome

Fit completed on 576 episodes, with 5,222 eligible decisions and 538
exploratory changes. On the 432 ordinary games per arm, the frozen actor
won 169 (39.12%), untrained exploration 166 (38.43%), and the incumbent
175 (40.51%). Paired lift against the incumbent was −1.39 percentage
points (95% interval −4.47 to +1.69). On 192 conservative-trader games
per arm the counts were 57, 55, and 70; lift against the incumbent was
−6.77 points (−11.77 to −1.77). The slight advantage over untrained
exploration did not reach the incumbent in either regime. The actor also
deviated fewer times than random exploration (345 vs 367 ordinary and
173 vs 186 strict), so those small gains are not evidence that it ranks
alternatives better at the same deviation rate. In a majority of changes
in both settings, it chose to end the turn instead of spending resources.
Neither independent strong validation nor release was attempted.

Raw SHA-256 `1b22dfe003267fb03f7c838c2e39157ab2d6e1374c0594b9c6f252e2343f671b`.
Verified all 2,448 terminal episodes, paired audit counts and an exact
training-only coefficient refit to within 1e−9. Full suite: 1,067 tests,
one skipped.
