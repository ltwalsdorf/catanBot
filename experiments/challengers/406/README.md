# Challenger 406: independent build-package replication

Replay the exact fixed policies from Challenger 405 on 144 new boards: incumbent, take the package's first action and replan, and commit to both legal actions. Four seats, six opponent orders and two trading styles give 3,456 matched complete games. No model was refit. Success required a gain of at least 1.5 percentage points over the incumbent in each style, more wins than first-move-only in each style, and a positive pooled 95% lower bound against the incumbent.

| Held style | Games per policy | Incumbent | First move only | Commit |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 576 | 236 | 240 | 239 |
| Conservative | 576 | 177 | 175 | 177 |

The fixed policy completed all 318 ordinary and 261 conservative scheduled builds, including packages the incumbent would have played naturally. It changed actions in 70 and 47 games. The pooled win-rate difference against the incumbent was +0.26 percentage points (95% paired board-bootstrap interval −0.61 to +1.13). This did not replicate the earlier preliminary lift; the fixed commitment is not advancing or being released.

`OPENBLAS_NUM_THREADS=1 python -m training audit_frozen_build_package --output experiments/challengers/406/replication.json`
