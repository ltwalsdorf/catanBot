# Challenger 302: prospective screen of the fixed early switch

Freeze Challenger 301's previously defined always-switch control, not its
learned selector. Use Robust Evolution 70 through setup and the first turns.
At the first clean own pre-roll decision at or after global turn 12, substitute
Winning Offer 55's exact policy parameters and derived weights once. Keep the
same bot instance, tracker, prior decisions and RNG. Preserve any active
guaranteed-win plan. No midgame RNG reset, cloned continuation or threshold
adjustment. Neither the number of victory points nor the resources at the
switch are used to choose when to switch.

On fresh 108-board ordinary and 48-board strict panels, all three arms
play the same seeds and four focal seats, with balanced six orders of one
exact incumbent, Graph Imitation and Frozen Planning. The ordinary main
comparison is against Robust Evolution 70 for the whole game. Full-game
Winning Offer 55 is an attribution control; stricter trader results are
diagnostic. Predefined ordinary screen: at least +1.5 percentage points
paired against the incumbent, no unfinished games. Passing this step only
qualifies the policy for independent incumbent mirror and strong validation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training validate_warm_switch --workers 7 --output \
  experiments/challengers/302/challenger-302-warm-screen.json
```

## Outcome

Completed all 1,872 fresh full games. The switch won 160/432 ordinary,
versus 169 for Robust Evolution 70 and 168 for Winning Offer 55. The
paired gain against Robust was −2.08 points (95% interval −5.25 to +1.08).
Against strict traders, the switch and Winning Offer each won 62/192,
while Robust won 72/192. The earlier clustered-continuation gain did not
replicate in the prospective screen. No mirror, strong panel or release.

Verified results and every switch boundary; first switches were evenly
distributed on turns 12–15 across seats. Full suite: 1,078 tests, one
skipped. Raw SHA-256:
`de3cca21703b50324c6ec75e770842fe812ab29e6e5dfc351fc6751e6cdcb958`.
