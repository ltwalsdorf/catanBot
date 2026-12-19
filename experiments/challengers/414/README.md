# Challenger 414: shared action ranking with stage adapters

Learn the change in terminal win probability between the incumbent's actual move and a different legal economic action. The paired source cases are divided by the score state observed by the focal bot: **late** if any player has at least seven points; **early** if the focal player has fewer than four and no player has six; **middle** otherwise. The state does not expose any opponent's hidden points. The comparison does not touch locked lines, winning choices, or states with an observed score of nine or higher.

To avoid confounding stage with an abundance of end-turn comparisons, each stage receives identical quotas for paid-vs-paid and paid-vs-wait cases, separately under each trade regime. The opposite action is drawn from a different legal action kind within a common heuristic quality window. Shared and stage-aware heads use identical training labels and public afterstate deltas:

- **Shared:** one linear ranker, already allowed to see turn and score context.
- **Offset:** shared slopes with more heavily regularized stage intercepts.
- **Adapter:** shared slopes plus more heavily regularized stage-specific slopes and intercepts.
- **Local:** one independently fit ranker per stage.

Each can keep the incumbent action if its predicted improvement is too small. Fixed always-switch and the incumbent are also compared. Common tapes pair each terminal continuation on the same state and opponent policies. Fit and held have 84 disjoint maps per fold, four focal seats, six rival orders, ordinary and conservative trading, and the exact incumbent plus Graph Imitation and Frozen Planning. This diagnostic tests the learned heads, not a release architecture.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_phase_adapter_rank \
  --output experiments/challengers/414/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_phase_adapter_rank \
  --input experiments/challengers/414/paired.json --output experiments/challengers/414/audit.json
```

## Result

Both folds supported all six stage/action cells in both trade regimes. The 96 fitting menus and 72 held menus produced 816 matched dice/draw tapes and 1,632 terminal continuations. There were 672 naturally played source games per fold.

| Held lineup | Anchor | Always switch | Shared | Offset | Adapter | Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 91 | 81 | 87 | 87 | 88 | 88 |
| Conservative | 73 | 68 | 74 | 74 | 72 | 71 |

Counts are wins out of 216 matched continuations per lineup. Stage-specific slopes changed the shared head's decision on only four ordinary and three conservative menus; the fitted adapter lost three wins against the incumbent in ordinary and one in conservative. Stage-only offsets produced the same final win totals as the shared ranker. None of the learned heads showed a repeatable gain against the incumbent across both regimes. No release.
