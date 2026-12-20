# Challenger 432: independent-tape agreement for legal move edits

Train the same compact cross-family action ranker three ways: using all fitting tapes, using their first halves, and using their second halves. Require a predicted margin of at least four points on the 0–100 probability scale from all three heads before replacing the incumbent's move. This tests whether agreement on separate sampled futures identifies better edits, not simply whether fewer edits helps. Unlike Ch415, which changed the training target at each menu, this keeps the same win-difference target in both fitted heads and applies agreement only after prediction. Unlike Ch386, it does not shrink the target.

Use only 160 previously archived fitting menus from Ch414 and Ch429. Both used the same base features, exact incumbent, and legal candidate generator; verify neither run's held boards entered the fit. The frozen comparator using pooled labels gets the same edit budget separately in each trade style and context bucket, selecting its highest-scoring moves. Also keep the natural move, always choosing the alternative, and the unadjusted pooled threshold as controls. Protect winning plans and eligibility exactly as in Ch429.

The new panel uses 72 fresh boards starting at 45147000, all four focal seats, all six opponent orders, and both ordinary and conservative traders with Robust Evolution 70, Graph Imitation and Frozen Planning as the actual opponents. Continue each selected legal alternative and its anchor on the same sampled future tapes. The two halves of the holdout evaluate whether any diagnostic gain repeats; they never change the coefficients, head agreement rule or required thresholds. Conditional continuations do not estimate a full-game win rate. Any subsequent comparison would need at least 1,008 independently scheduled complete games per policy per lineup.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_tape_consensus_rank --output experiments/challengers/432/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_tape_consensus_rank --input experiments/challengers/432/paired.json --output experiments/challengers/432/audit.json
```

## Result

The 576 natural source trajectories yielded all 48 requested legal menus, with twelve paired tapes each (1,152 completed terminal continuations). Counts below are terminal wins out of 288 paired tapes in each trading regime.

| Held lineup | Natural move | Always alternative | Pooled ranker | Same-budget pooled | Tape consensus |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 134 | 126 | 128 | 128 | 128 |
| Conservative | 114 | 103 | 107 | 107 | 107 |

Consensus made exactly the same five ordinary and three conservative edits as both pooled controls. Every edit was in a spend-versus-wait menu; no paid-versus-paid edit cleared the threshold. The agreement rule added no useful discrimination in this diagnostic. No prospective performance comparison, release, or Pages changes. The full test suite ran 1,438 tests with one skip and no failures.
