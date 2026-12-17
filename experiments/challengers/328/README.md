# Challenger 328: board-supported economic move selection

This experiment fits a cautious selector using only the verified Ch327 fitting corpus. It learns a compact action-relative baseline and empirical terminal differences in fixed neighborhoods, defined by ordered broad action families and focal score band (3–5 or 6–7). All observations on one board contribute one neighborhood mean; six different fitting boards in both trader regimes are required. For each regime the historical mean is shrunk toward the compact score using ten prior equivalents. A variance penalty and noise floor penalize poor support. The lower of the two scores must clear the predeclared 3.5-point margin; the method does not read a regime flag at play time and the score is not a formal confidence interval.

On new boards, the study replays actual incumbent legal menus including at most one candidate per alternate family. Each arm proposes at most one alternative. The census counts actual unlocked decisions, support, edits, and affected trajectories without opening any terminal outcome. A paired continuation test is opened only if both regimes have at least six affected trajectories and four different boards. The fresh proposal screen is conditional on the sampled game states, not a prospective full-game result. Exact opponent composition, seat and order balance, and guaranteed-win guards remain unchanged.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_supported_move_rank --output experiments/challengers/328/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_supported_move_rank experiments/challengers/328/paired.json experiments/challengers/328/audit.json
```

## Result

Thirteen of the 30 fitted neighborhoods had enough independent board support in both regimes. Across 288 fresh trajectories, ordinary play presented 1,976 legal menus (1,788 with at least one supported alternative), and conservative play presented 2,037 (1,819 supported). Neither selector proposed a different action on any of the 4,013 menus at the frozen margin. That is an intervention-exposure failure, not a tie measured in prospective full games. The audit reproduced the model and fresh census. No terminal test was opened, no screen was run, and no public model changed.
