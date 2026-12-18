# Challenger 375: can we predict which opening road routes survive?

On untouched boards, follow Robust Evolution 70's actual first road and the
natural rival snake draft. Measure whether a short target is still reachable
before our own second settlement. The primary label changes only rival
settlements; rival roads and the focal player's second settlement are recorded
as separate loss sources. The fourth seat has no intervening opponent picks
and is audited, but is not included in the model fit or headline metrics.

The comparison freezes three logistic forecasts after 96 fit boards: simple
geometry, plus distance to the nearest visible rival settlement, and plus
the fraction of three public Ch374 draft proxies predicting a roadblock.
No outcome, opponent hand or actual future tile choice is a feature.

| Held targets | Targets / rival losses | Geometry Brier | Proximity Brier | Shadow Brier |
|---|---:|---:|---:|---:|
| All | 1,542 / 855 | 0.1561 | 0.1565 | 0.0917 |
| New-port targets | 243 / 58 | 0.1220 | 0.1225 | 0.0605 |

Brier score is mean squared probability error, so lower is better. The
mean board-level gain over proximity-only on new-port losses had a 95%
interval of 0.0274 to 0.0923. Six additional new-port targets disappeared only
because of the focal player's own second settlement. This supports the
forecast as a feature, not a decision rule or win-rate claim. Predicting
access on the incumbent's actual route does not establish value on alternate
roads. No full-game winner labels were collected and no model was published.

768 setup trajectories, 3,954 targets including the fourth seat. Audit
reproduced the frozen model and metrics; 1,298 tests ran with one skip.

`python -m training fit_opening_route_survival --output experiments/challengers/375/paired.json`  
`python -m training audit_opening_route_survival experiments/challengers/375/paired.json`
