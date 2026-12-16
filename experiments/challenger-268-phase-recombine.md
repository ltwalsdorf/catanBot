# Challenger 268: Frozen phase specialists, factorial recombination

**Decision:** reject: disjoint selection. Exact incumbent: Robust Evolution 70, `classic-knight-preroll-v1`.

Three previously tested specialists affect disjoint decisions: graph-linked settlement piece value for paid construction (Ch267, strength 2.7), early project switching value for the return settlement (Ch265, strength 4.0), and legal compound road/settlement recipes when discarding (Ch264, strength 2.5). Each retains its original setting and restrictions. Masks are `[paid build, return settlement, discard]` and test the full on/off factorial. Hard trade defense and same-turn win proofs remain inherited. Four parity runs verified complete action sequence identity of the zero mask and each singleton with its individual archived implementation against three exact incumbent opponents.

The goal is to check whether individually weak specialists complement one another, rather than multiply degrees of freedom by adjusting weights on the same boards. Best fitted singleton: `010`. A stack can move to disjoint selection only if it clears the incumbent fit margin (+1.0 pp), strict floor, ordinary two-block stability and a +0.5 pp raw gain over the best fitted singleton. The same paired advantages are required again in disjoint selection before any formal screen. No phase strengths are refitted.

## Matched games
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 144 | incumbent: 55, 001: 56, 010: 59, 011: 62, 100: 50, 101: 56, 110: 55, 111: 63 |
| fit_strict | 96 | incumbent: 35, 001: 36, 010: 33, 011: 35, 100: 34, 101: 38, 110: 33, 111: 36 |
| selection | 240 | incumbent: 98, 111: 101, 011: 92, 010: 96 |
| selection_strict | 120 | incumbent: 40, 111: 49, 011: 47, 010: 41 |

3,360 complete games. For each board all four focal seats are paired; mixed panels cover the six rotations of actual incumbent, Graph Imitation and Frozen Planning. The strict response layer declines net-paying trade acts.

## Selection interpretation
The full stack gained three ordinary wins overall but split sharply across the two order-balanced blocks: +6.67 and -4.17 percentage points. The latter missed the preset -2.50-point floor. Its strict improvement (49 vs 40 out of 120; paired difference +7.50 pp, approximate 95% interval +0.79 to +14.21 pp) is encouraging for those opponents but does not rescue the ordinary result. No formal screen, mirror or strongest holdout was reached.

## Separate behavior audit and runtime
- Ordinary, 72 matched sets complete and 0 censored:
  - `010`: 28 wins, 72 supported menus, 11 overrides; 302 settlement placements including setup, 109 cities.
  - `111`: 25 wins, 526 supported menus, 102 overrides; 301 settlement placements including setup, 115 cities.
  - `incumbent`: 27 wins, 0 supported menus, 0 overrides; 305 settlement placements including setup, 106 cities.
- Strict, 72 matched sets complete and 0 censored:
  - `010`: 22 wins, 72 supported menus, 12 overrides; 293 settlement placements including setup, 113 cities.
  - `111`: 21 wins, 538 supported menus, 98 overrides; 284 settlement placements including setup, 108 cities.
  - `incumbent`: 22 wins, 0 supported menus, 0 overrides; 294 settlement placements including setup, 108 cities.

The descriptive audit is not a substitute for a locked qualification step. It compares a stack chosen from fitting, the best singleton and the exact incumbent on distinct trajectories. Native Play ran 16 legal games with 120 supported choices in the staged stack and no rival hand disclosure. Full suite: 999 tests, one skip.

- Matched board trace SHA-256: `c424fb1d8c11465f426d6cf4d9263cf0278dc50b0e7b13f03ad0e5c613d90bf1`
- Audit SHA-256: `254df75084b27831587e0e7933bdfcaeff3557ed90ee3e103d281dad57f57aca`
- Native trace SHA-256: `2c526f19506b9cb6020cbf6044ee0d6998a922bf00ac458af7536ea3225aef4c`
