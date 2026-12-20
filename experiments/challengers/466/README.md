# Challenger 466: Prospective recent-request robber test

Freeze the Ch465 wheat/ore, same-victim switch unchanged. An incremental per-seat history of actor-visible events supplies its input. The exact incumbent chooses first and keeps every protected or certified move. The other three seats are unchanged Robust Evolution 70, Graph Imitation and Frozen Planning. Candidate and control start on the same deterministic board and game seed.

The two independent 252-board panels begin at 48547000 (ordinary) and 48549000 (strict). Each uses all four focal seats and balances the six opponent orders. Six fixed 42-board shards each cover both markets. The archive records both exact winners, turn/VP, intervention traces and hashes of the full action sequence. Do not compare or interpret partial-panel win rates. No tuning or selective changes to the fixed sample. A qualifying full comparison requires at least +1.5 percentage points in each market before the independent confirmation and mirror gates. Nothing deploys from this checkpoint.

```sh
python -m training validate_robber_recent_request --shards 0 1
python -m training audit_robber_recent_request_panel --output experiments/challengers/466/audit.json
```

The audit verifies hashes and balance, replays complete games and checks incremental public history against all 24 original Ch465 decision probes. Resume the same configuration with the remaining shard numbers.

Checkpoint: shards 0 and 1 contain 336 completed games per policy in each lineup (1,344 simulations total). No performance comparison is reported. Shards 2–5 are the remaining fixed schedule, not new candidates.
