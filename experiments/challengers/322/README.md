# Challenger 322: distinct two-action construction plans

A bank/port exchange can fund an otherwise unaffordable city or settlement. A paid road can make a genuinely new connected settlement site buildable. This experiment searches for those two legal sequences only. The focal decision and board come from actual Robust Evolution 70 play. The first move must differ from the incumbent, and the exact target build must be absent from the incumbent's remaining deterministic turn. An incumbent continuation that purchases a hidden card, starts trade with a rival, plays a development card, or enters a guaranteed action queue is not a clean deterministic comparison and is excluded. All possible and excluded counts are reported as trajectory counts, not independent positions. No claim about all Catan turns follows from this restricted census.

The initial 24-board-per-fold no-label pilot was too sparse. The fixed expanded census includes that original block plus the next 48 contiguous boards in each fold, with no change to the move test, feature schema, or threshold. The folds remain disjoint with all seats and six opponent orders, ordinary and conservative trading, each with the exact incumbent plus Graph Imitation and Frozen Planning. At most one position per direction per trajectory enters the preflight manifest.

If coverage qualifies, each selected position uses four matched terminal futures and three arms: the literal incumbent choice, the alternate first move alone followed by the incumbent, and the full alternate bundle followed by the incumbent. Two models fit terminal differences against the controls separately. Before any holdout outcomes, the learned decision rule freezes the margin and requires that both fitted models favor the full bundle. Terminal results would still be conditional interventions, not a deployed policy win rate. The deduplication uses a deterministic incumbent continuation and is not a license to use realized held futures to choose moves.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_distinct_turn_plans --boards 72 --output experiments/challengers/322/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_distinct_turn_plans experiments/challengers/322/paired.json experiments/challengers/322/audit.json
```

## Result

The expanded 1,152-game census supported both directions, and the audit confirmed that its initial blocks exactly reproduce the archived no-label pilot. There were 57 fit and 48 held positions and 1,260 completed paired terminal continuations.

| Opponents | Incumbent | First move only | Full bundle | Learned selector |
|---|---:|---:|---:|---:|
| Ordinary | 44/96 | 46/96 | 47/96 | 44/96 |
| Conservative traders | 50/96 | 50/96 | 44/96 | 50/96 |

The selector changed just one ordinary decision and no conservative decisions. Forcing the full second move gained one win beyond the first-move-only control in ordinary continuations but lost six against conservative traders. The diagnostic did not qualify. The full repository suite ran 1,148 tests with one skip. No prospective full-game screen and no change to the published bot.
