# Challenger 385: all-pairs supervision versus just the runner-up

In an exact incumbent game, find the first legal post-roll menu with three or four distinct economic families, including at least two of road, bank and development purchase. Keep the incumbent's exact action, then select the incumbent-scored best move per other family. Preserve awarded points, funded structures and protected win sequences. Simulate the same future chance tapes for every option, after which the exact incumbent continues.

The single-comparison fit sees only incumbent versus highest-scored alternative. The all-pairs fit sees every unordered pair, including alternatives versus alternatives, with equal total menu weight. It is one linear value head built from public feature differences. Both selectors can choose from the same full menu and use the same threshold. This is a test of supervision coverage, not a claim about equal simulation cost.

The 1,152 source trajectories or prefixes covered 72 fitting and 72 held boards, all focal seats and both trader regimes. There were 44 fitting and 36 held menus, with 1,196 complete terminal continuations. Fit was frozen before held outcomes.

| Held regime | Incumbent | Always runner-up | Single pair | All pairs |
|---|---:|---:|---:|---:|
| Ordinary | 51/108 | 49/108 | 40/108 | 49/108 |
| Conservative | 57/108 | 49/108 | 46/108 | 54/108 |

All-pairs supervision reduced held margin mean squared error from .04886 to .04145 ordinary and .07720 to .05903 conservative, but the constant zero-effect baseline was still better (.03781 and .05710). The all-pairs model changed just one ordinary menu and seven conservative menus and won fewer continuations than the incumbent in both regimes. No prospective screen or release. The audit reproduced the fit and held aggregates. 1,315 tests ran, one skipped.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_menu_contrast_rank --output experiments/challengers/385/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_menu_contrast_rank experiments/challengers/385/paired.json experiments/challengers/385/audit.json
```
