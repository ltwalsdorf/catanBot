# Ch485: fixed opening launch-flexibility benchmark

Freeze the Ch484 fixed first-settlement proposer exactly, without its fitted rejector or any threshold tuning. The candidate applies a legal nomination once at its first settlement; the incumbent plays as released. Both then make all later choices with the same incumbent code, including the two opening roads and second settlement. The three real rival policies are Robust Evolution 70, Graph Imitation and Frozen Planning. Candidate and control share the board, initial deck and fixed independent dice tape.

Two disjoint 252-board panels begin at 50447000 (ordinary) and 50449000 (conservative), with four focal seats and all six balanced opponent orders. Six fixed 42-board shards cover both markets. No partial win-rate judgment: the complete study must have 1,008 finished games per policy per lineup. A result below +1.5 percentage points in either market does not advance; final 3,024 and mirror validation are separate release gates. Nothing deploys from this checkpoint.

```
python -m training validate_launch_portfolio --shards 0 1 2 3 4 5
python -m training audit_launch_portfolio_panel --output experiments/challengers/485/audit.json
```

Resume with exactly the missing shard numbers. The archive audits pinned files, all seat/order assignments, both policy replays on representative full games, and 28 exact archived Ch484 held prefix decisions for implementation parity (not used as prospective outcomes).

## Complete prospective result

All six shards finished with no unfinished games: 1,008 games per policy per lineup (4,032 actual full simulations). The paired intervals group the four seats by board.

| Lineup | Frozen alternate | Robust Evolution 70 | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 413/1,008 | 420/1,008 | −0.69 pp | −1.97 to +0.58 pp |
| Conservative | 347/1,008 | 356/1,008 | −0.89 pp | −1.86 to +0.08 pp |

The overlay edited 99 ordinary and 68 conservative games. Neither market met the +1.5-percentage-point gate; neither interval reaches that gate. This larger comparison did not confirm the gains seen in the conditional opening replays. No continuation to final release validation, no release, no site changes. Audited 24 whole-game replays and all 28 archived intervention prefixes. Full suite: 1,578 tests, one skip.
