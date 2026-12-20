# Challenger 465: Robber response to a recent public resource request

When the natural robber action steals from a current leading rival, look for a visible offer in which that rival asked specifically for wheat or ore. The most recent offer supersedes older offers. Treat a roll by that player, a completed trade involving that player, or a city they have built as invalidating the request. An offer is a noisy clue about intent, not proof of a hand or a planned city. Use only events the focal actor can see.

With the victim fixed, compare the literal incumbent action with the legal tile blocking the strongest production of the requested resource. Require at least three blocked pips of that resource for the rival, no increase in the focal bot's blocked production, and an incumbent-score gap of no more than eight. Keep responses, all later policies and the random tape otherwise matched. Count requested-resource production actually received by the rival and whether they upgraded a city through the end of their next turn; censor this mechanism comparison if either game ends before that boundary. Terminal win indicators still include those endings.

Census 84 boards across all seats and six balanced opponent orders with actual Robust Evolution 70, Graph Imitation and Frozen Planning, in both markets. Select at most 12 menus per market, on distinct boards within that market, and use eight paired continuations per menu. These are conditional diagnostics, not prospective game win rates.

```sh
python -m training train_robber_recent_request --output experiments/challengers/465/paired.json
python -m training audit_robber_recent_request --report experiments/challengers/465/paired.json --output experiments/challengers/465/paired.audit.json
```

## Results

Coverage was 59/336 ordinary and 58/336 strict trajectories. Twelve distinct boards per market supplied 96 tapes each. Natural / request-aware:

| Market | Requested resource produced (complete pairs) | Rival city upgrades (complete pairs) | Focal terminal wins (all pairs) |
| --- | --- | --- | --- |
| Ordinary | 45 / 25 (93 pairs) | 0 / 0 (93) | 38 / 39 (96) |
| Strict | 29 / 8 (87 pairs) | 3 / 1 (87) | 36 / 39 (96) |

Three ordinary and nine strict mechanism pairs were censored by an early finish. Targeted production fell in both markets, but lower receipts alone do not establish an improvement. These conditional counts justify testing the unchanged policy prospectively on untouched boards, not an estimated win rate or a release.
