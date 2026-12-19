# Challenger 415: repeatable signs in paired terminal outcomes

A positive average across paired simulations may be driven by one set of dice and deck samples. This experiment compares a ridge ranker trained on the ordinary average of the eight within-tape win differences with an identically regularized ranker whose target is nonzero only when the two predetermined four-tape halves have the same nonzero sign. The repeat target uses the smaller absolute half mean, preserving its sign. It is a deliberately conservative target, not an unbiased win-rate estimate.

Both heads see the same public/legal action features, same incumbent action and cross-family alternative, same fit boards, and exact champion, Graph Imitation, and Frozen Planning opponents with separate conservative-trader games. Board seeds are disjoint between fit and holdout, with the same seats, balanced opponent-order schedule, and stage/family coverage rules as Ch414. No held outcome enters the fit or scaling. Each branch starts from an actual legal decision and reruns to a terminal win with paired dice and future randomness.

Scores use a 0.04 override threshold after the repeat head is rescaled to the pooled head's training-menu RMS (capped at 8×). A comparison-only pooled head uses the same number of held edits as the repeat head, ranking by score without consulting held outcomes; this diagnoses whether a difference is merely from editing less often. Promotion to a separate prospective full-game screen requires at least six repeat edits and six differences from equal-count pooled choices, at least three net wins over the best reference, and no loss in either tape half, in both trading styles. These paired continuations are not a release benchmark.

Reproduce from the repository root:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_paired_sign_rank --output experiments/challengers/415/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_paired_sign_rank --input experiments/challengers/415/paired.json --output experiments/challengers/415/audit.json
```

## Held-out result

| Trading style | Anchor | Always alternate | Pooled | Repeat sign | Pooled at repeat edit count |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 126 | 114 | 123 | 123 | 121 |
| Conservative | 115 | 116 | 114 | 114 | 114 |

Each row covers 288 matched tapes from 36 held menus. The repeat head selected only 3 ordinary and 5 conservative alternatives, and differed from the exposure-matched pooled head on two menus in each style. Only 13/72 held menus had a nonzero effect in the same direction in both tape halves; 12/72 flipped direction; 28/72 had a zero in exactly one half. The transformed target did not increase held wins. No full-game screen, release, or changes to Pages.

There were 84 fit and 84 held board seeds (672 source trajectories per split), 96 fit menus and 72 held menus, and 1,344 paired tapes (2,688 terminal branches) in total. The complete repo suite ran 1,400 tests with one skip.
