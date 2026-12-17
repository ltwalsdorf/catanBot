# Challenger 321: rank moves that can help against either trading style

The pooled Ch319 model did not gain consistently across trading regimes. This experiment keeps the same training samples and legal-move features but fits a shared head with strongly regularized regime-specific residuals. It compares the pooled model, the joint shared mean, and a ranker that takes the lower predicted gain across the two heads. At decision time the robust ranker uses both heads, not a supplied or inferred label for the opponents. All arms use the same 3.5-point prediction margin, and the original response is preserved when no candidate crosses it.

Only Ch319 fitting outcomes are read for training. The full model is frozen before any new outcomes on the independent seed band. New games contain the exact current incumbent plus Graph Imitation and Frozen Planning, all four focal seats, six rival orders, and both trading regimes. The predeclared census draws four complete menus per bank/buy/road/end × score band × regime cell. The proposed changes leave guaranteed wins and legal action generation under the existing planner. Each choice branches on four common futures; after that one intervention, game play returns to the incumbent. Conditional terminal continuations are not a prospective full-policy win rate.

The diagnostic requires at least six changed decisions per regime, an advantage over the incumbent in both halves of both regimes, no loss to either fitted control in those halves, and a positive lower board-cluster bootstrap bound. No change to the threshold after held outcomes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_regime_robust_rank --output experiments/challengers/321/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_regime_robust_rank experiments/challengers/321/paired.json experiments/challengers/321/audit.json
```

## Result

| Opponents | Incumbent | Pooled | Joint mean | Worse of two heads |
|---|---:|---:|---:|---:|
| Ordinary | 62/128 | 58/128 | 56/128 | 57/128 |
| Conservative traders | 53/128 | 47/128 | 47/128 | 47/128 |

The worst-regime rule made fewer changes (6 and 9) but did not avoid the losses. The audit verified 64 distinct frozen menus and 852 completed, paired continuation games. The full suite ran 1,145 tests with one skip. The run is archived without full-game screening or a release; View and Play remain unchanged. An initial missing import stopped a first pass at census, before any terminal labels; rerunning after the import fix kept the frozen boards, fit and threshold unchanged.
