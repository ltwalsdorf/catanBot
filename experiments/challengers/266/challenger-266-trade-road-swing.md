# Challenger 266: Domestic quotes and Longest Road transfers

**Decision:** reject: no road-award trade profile cleared both fit controls. Incumbent: exact Robust Evolution 70, `classic-knight-preroll-v1`.

## What changed
An equal-card trade is sometimes a giveaway if it supplies its recipient the final wood or brick for a paid Longest Road swing. The challenger considers only a trade that the shipped policy was about to accept or confirm, equal card count, no standing finish proof, and no newly funded point build or development purchase for the focal player. The control prices generic newly funded one-road builds. The treatment prices a newly funded one- or two-road path to a new award from public board state. Legal extension edges and holder-tie rules are evaluated after each proposed edge, and the hand estimate conditions on the opponent having their quoted payment. An opponent who acts now is weighted more heavily; displacing our own award adds exposure. No actual rival hand or future dice is read.

This is a *guarded* search, not a complete proof of every swing: branches below a three-road visible/realized threshold and deficits beyond the simple two-edge length-growth prefilter may be excluded even where a bridge could join trails. It cannot cover development-card roads, future trades, or intervening builds. The whole road bill must fit at once. The geometric arm is intended to veto fewer irrelevant trades, not generically tighten acceptance.

## Fit
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 84, weight-0.16-generic: 83, weight-0.16-road: 84, weight-0.3-generic: 83, weight-0.3-road: 84 |
| fit_strict | 120 | incumbent: 41, weight-0.16-generic: 42, weight-0.16-road: 41, weight-0.3-generic: 42, weight-0.3-road: 41 |

1,680 completed games with four focal seats, six mixed-rival orders and paired ordinary dice. Mixed opponents are the exact incumbent, Graph Imitation and Frozen Planning; strict opponents refuse net-paying trade acts. The geometry proposal must improve ordinary fit by +1.0 points over the champion and +0.5 over its matched generic arm, meet the strict fit floor and then clear the independent gates before release.

## Independent audit and native Play
- Ordinary: 72 complete paired trajectories, 0 censored.
  - incumbent: 29 wins, 0 supported exchanges, 0 positive required road counts, 0 vetoes, 23 Longest Road holdings at finish.
  - weight-0.16-generic: 31 wins, 15 supported exchanges, 15 positive required road counts, 13 vetoes, 24 Longest Road holdings at finish.
  - weight-0.16-road: 28 wins, 15 supported exchanges, 3 positive required road counts, 2 vetoes, 22 Longest Road holdings at finish.
- Strict: 72 complete paired trajectories, 0 censored.
  - incumbent: 20 wins, 0 supported exchanges, 0 positive required road counts, 0 vetoes, 23 Longest Road holdings at finish.
  - weight-0.16-generic: 19 wins, 21 supported exchanges, 21 positive required road counts, 20 vetoes, 22 Longest Road holdings at finish.
  - weight-0.16-road: 20 wins, 18 supported exchanges, 7 positive required road counts, 1 vetoes, 24 Longest Road holdings at finish.

In the generic control a positive road count means its assumed one-road purchase, not a verified award path. Audit counts summarize distinct trajectories, not causal samples from identical board states. Private staged native Play completed 16 legal games with hidden opponent hands and 2 supported exchange evaluations; no publish. Full suite: 992 tests, one skip.

- Board log SHA-256: `117ea9774caef5e425bb251c6911801370144109da29ea5e46ca6d792a4a9854`
- Audit SHA-256: `ec728e44433e5397dab1ce02095c22fd88422cea4a4885e359718e51d28e0911`
- Native Play SHA-256: `31cb03818bd5ab3288a729aeb048131159cf8ade66fb8705eaa19f4d7e572f87`
