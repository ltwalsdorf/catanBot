# Challenger 263: Public award runway

**Decision:** reject: no contextual runway profile cleared both fit controls. Exact live incumbent: Robust Evolution 70, `classic-knight-preroll-v1`.

## Hypothesis and policy

The same winning-score pressure can call for different investments on different boards. The score-only control pushes toward buying development cards at four or five points and toward roads at seven or eight. The contextual challenger instead uses relative road/army runway: the public award target, current legal longest road or visible knights, publicly remaining pieces/cards, and the acting seat's hand and current production. Already-owned knights reduce the need to buy more; observational bounds on unknown knights do not reveal the deck or other hands. The adjustment is signed across road/development investments and applied to ordinary paid scores between four and eight points, with current held awards, hard trade rules, exact finish search, and terminal scores retained.

Runway is a bounded ranking proxy, not an award probability or exact plan to ten. It does not forecast rival sequences, solve hypothetical road extensions, or count Knight timing beyond current ownership. Two frozen magnitudes (0.65 and 1.40) test the value of context relative to the same-size score-only bias and the original policy. Configs were set before simulation; no audit feedback or held seed reuse.

## Matched games

Same starting seed, natural dice, four focal seats, and all six rival orders. The lineup contains the actual incumbent, Graph Imitation and Frozen Planning. The strict variant refuses net-paying accepts, confirmations and counters. Reported win differences are percentage points.

| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 97, weight-0.65-score: 97, weight-0.65-context: 98, weight-1.4-score: 100, weight-1.4-context: 99 |
| fit_strict | 120 | incumbent: 38, weight-0.65-score: 39, weight-0.65-context: 37, weight-1.4-score: 35, weight-1.4-context: 38 |

| Fit variant | Ordinary vs incumbent | Strict vs incumbent | Ordinary vs matched score-only |
| --- | ---: | ---: | ---: |
| weight-0.65-score | +0.00 | +0.83 | +0.00 |
| weight-0.65-context | +0.46 | -0.83 | +0.46 |
| weight-1.4-score | +1.39 | -2.50 | +0.00 |
| weight-1.4-context | +0.93 | +0.00 | -0.46 |

1,680 completed fit/validation games. To reach the ordinary screen, context must beat the matched score control by at least 0.5 points, beat the incumbent by at least 1 point, and clear the strict fit floor. Screen, exact-incumbent mirror, and independent strong gate remain unchanged.

## Independent audit, runtime and reproducibility

- Ordinary, 72 complete, 0 censored:
  - incumbent: 29 wins, 28 held Longest Road, 19 held Largest Army at finish, 578 road placements (includes setup), 365 development buys and 0 adjusted score calls.
  - weight-1.4-context: 28 wins, 27 held Longest Road, 18 held Largest Army at finish, 581 road placements (includes setup), 363 development buys and 4134 adjusted score calls.
  - weight-1.4-score: 29 wins, 25 held Longest Road, 19 held Largest Army at finish, 571 road placements (includes setup), 369 development buys and 4832 adjusted score calls.
- Strict, 72 complete, 0 censored:
  - incumbent: 21 wins, 16 held Longest Road, 15 held Largest Army at finish, 563 road placements (includes setup), 371 development buys and 0 adjusted score calls.
  - weight-1.4-context: 21 wins, 17 held Longest Road, 14 held Largest Army at finish, 572 road placements (includes setup), 371 development buys and 4312 adjusted score calls.
  - weight-1.4-score: 19 wins, 13 held Longest Road, 20 held Largest Army at finish, 544 road placements (includes setup), 397 development buys and 5018 adjusted score calls.

- The action and award counts are descriptive; different trajectories are not matched position-by-position.
- Native Play request interface: 16 complete staged games with legal actions and opponent hand privacy, 880 adjusted score calls. This does not change live Play.
- Tests: 983 with one skip.
- Board trace SHA-256: `8f39cb2ce7f293271f611e5e192254e7d84b6af4a696444fb90dfc1138d4eeb3`
- Audit SHA-256: `e583a4f188fb2d632b0beda6151f2783be71329ca900d118999ce48265ac0857`
- Native Play trace SHA-256: `91fa12d4828e2b0c99bba6de748ec9de1b9819b0adf027da722d7a94c9012920`
