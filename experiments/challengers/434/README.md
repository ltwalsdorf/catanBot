# Challenger 434: learning the three ways a legal move changes a result

Fit a small three-class model on 320 compatible archived fitting menus from Ch414, Ch423, Ch429, and Ch433. On each common future tape, a legal alternate can spoil an incumbent win, rescue an incumbent loss, or leave the focal win indicator unchanged. Give every menu equal weight regardless of the number of tapes and predict all three rates. The ranking score is rescue probability minus spoil probability. Compare with ridge trained directly on the paired mean wins from those same menus and features, including a ridge comparison with exactly the same number of proposed edits per trading style and menu type. No archived held boards enter fitting.

Fresh boards use the actual incumbent's legal economic proposals and its safeguards. Only public/current decision features visible to the focal player enter the heads. Actual opponents are Robust Evolution 70, Graph Imitation, and Frozen Planning, in ordinary and conservative trading conditions, with all seats and all six opponent orders. Conditioned forks are diagnostic, not a fresh full-game win-rate comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_paired_swing_rank --output experiments/challengers/434/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_paired_swing_rank --input experiments/challengers/434/paired.json --output experiments/challengers/434/audit.json
```

## Result

The 320 archived menus contained 1,408 paired fitting tapes; the fresh 576 source trajectories supplied 48 held menus and 960 terminal continuations. Each held row counts wins on 240 matched future tapes.

| Held lineup | Natural move | Always alternative | Ridge | Edit-matched ridge | Three-class head |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 97 | 81 | 97 | 97 | 97 |
| Conservative | 72 | 65 | 69 | 72 | 72 |

The three-class head slightly reduced squared error of the expected win difference versus ridge, but its distribution error was worse than predicting the constant fitting class rates in both lineups. It proposed zero held edits, and ridge proposed just two conservative edits. The richer target did not advance to a prospective performance test. No changes to Pages or the live bot. Full suite: 1,445 tests, one skipped, no failures.
