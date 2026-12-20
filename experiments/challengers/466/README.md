# Challenger 466: Prospective recent-request robber test

Freeze the Ch465 wheat/ore, same-victim switch unchanged. An incremental per-seat history of actor-visible events supplies its input. The exact incumbent chooses first and keeps every protected or certified move. The other three seats are unchanged Robust Evolution 70, Graph Imitation and Frozen Planning. Candidate and control start on the same deterministic board and game seed.

The two independent 252-board panels begin at 48547000 (ordinary) and 48549000 (strict). Each uses all four focal seats and balances the six opponent orders. Six fixed 42-board shards each cover both markets. The archive records both exact winners, turn/VP, intervention traces and hashes of the full action sequence. Do not compare or interpret partial-panel win rates. No tuning or selective changes to the fixed sample. A qualifying full comparison requires at least +1.5 percentage points in each market before the independent confirmation and mirror gates. Nothing deploys from this checkpoint.

```sh
python -m training validate_robber_recent_request --shards 0 1
python -m training audit_robber_recent_request_panel --output experiments/challengers/466/audit.json
```

The audit verifies hashes and balance, replays complete games and checks incremental public history against all 24 original Ch465 decision probes. Resume the same configuration with the remaining shard numbers.

## Final results

All six predeclared shards finished with zero unfinished games: **1,008 games per policy per lineup**, 4,032 full simulations chosen before outcomes were read. The paired 95% intervals use boards, not individual seats, as independent units.

| Lineup | Challenger wins | Robust Evolution 70 wins | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 426/1,008 | 424/1,008 | +0.20 pp | −0.76 to +1.15 pp |
| Strict | 350/1,008 | 353/1,008 | −0.30 pp | −1.42 to +0.82 pp |

The overlay changed at least one robber placement in 181 ordinary and 213 strict games, so lack of exposure does not explain the small observed differences. Neither lineup met the +1.50 pp advancement criterion. No continuation to release validation, no model release, and no changes to the published site. Reproduce the second checkpoint with `--shards 2 3 4 5` or the entire panel with `--shards 0 1 2 3 4 5`.
