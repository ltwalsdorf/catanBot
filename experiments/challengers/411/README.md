# Challenger 411: temporary strategy review under visible pressure

Test two bounded schedules for borrowing the exact released Winning Offer 55 evaluation coefficients, leaving the actor class, observation history, RNG state, and other configuration intact. The incumbent plays setup and the early game. Starting at the first focal pre-roll boundary on or after global turn 20, compare:

- **Anchor:** exact Robust Evolution 70 throughout.
- **Calendar:** borrow the predecessor for at most the first four focal turns in the window.
- **Pressure:** review up to eight focal turns and borrow for at most four, only when the focal bot trails the leading opponent by at least one observable point and the opponent has at least as much unblocked production or at least two more cards.

The router can choose one full schedule at the shared first boundary using economic observations and a ridge fit on paired terminal wins. It is compared with both fixed schedules, a fit-only constant choice, and frequency-preserving shuffled assignments within seat, rival order, and trade regime. Calendar and pressure share a cap, but can use different numbers of turns: any difference is not exclusively a timing effect. Changes are applied only at clean turn boundaries without interrupting a committed winning line; there is at most one review per focal turn even if playing a Knight returns the game to pre-roll. A visible score of 9 or higher disables borrowing. The activity counter called `moves` in the raw metric sums **borrowed policy turns**, not changed actions. Actual changes are measured by complete action-trace disagreement.

Fit: 48 maps. Untouched held: 72 different maps. All four seats and balanced opponent orders, exact incumbent/Graph Imitation/Frozen Planning with ordinary and conservative trading, three full-game policies sharing initial state and dice streams.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_temporary_pressure_router \
  --output experiments/challengers/411/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_temporary_pressure_router \
  --input experiments/challengers/411/paired.json --output experiments/challengers/411/audit.json
```

## Result

The fit and held sets totaled 2,880 completed games across three policies. The corrected final run counts distinct focal turns without double-counting a post-Knight return to pre-roll.

| Held lineup | Anchor | Calendar | Pressure | Learned router |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 103 | 108 | 102 | 104 |
| Conservative | 95 | 98 | 101 | 95 |

Each entry is wins out of 288 full games. Calendar changed 114 ordinary and 101 conservative game traces; pressure changed 66 and 58, and the learned router changed 41 and 19. Calendar's gains were +1.74 and +1.04 percentage points, and pressure lost a win in the ordinary lineup. The learned schedule did not beat the fixed choices or the shuffled comparator in either lineup. These results do not qualify a release.
The paired, board-clustered 95% intervals for calendar are −1.22 to +4.70 percentage points (ordinary) and −2.09 to +4.17 (conservative); neither excludes no gain.
