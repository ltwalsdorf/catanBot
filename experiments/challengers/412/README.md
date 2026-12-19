# Challenger 412: independent four-turn calendar replication

Ch411's fixed calendar schedule gained 5 ordinary and 3 conservative wins out of 288 per regime. Those uncertain results did not support promotion. This run freezes and repeats only the calendar arm and its exact incumbent comparator. The focal bot uses Robust Evolution 70 during setup and the early game, then on up to the first four focal turns beginning at global turn 20 borrows the exact Winning Offer 55 weights when permitted by the original schedule. It restores the incumbent weights afterward. No schedule duration, parameters, or activation rules are refitted.

The archive uses 144 fresh board seeds, disjoint from Ch411's fit and held seeds. All four focal seats, six balanced rival orders, and the same two trading regimes are included. Opponents in both regimes are exact Robust Evolution 70, Graph Imitation, and Frozen Planning (conservative wrappers only in the stricter regime). Within a pair, the policies share the board, focal seat, opponents, seed, and dice stream. Full action-trace hashes separate real behavior changes from parameter borrowing that yielded the same play.

This confirmation requires at least +1.5 percentage points against the anchor in both regimes, no negative net win difference in either alternating six-board block split, and a positive lower 95% paired-board bootstrap bound across regimes. This is a prerequisite to a possible follow-up screen rather than a release rule: the locked prospective, mirror, and final gates still apply.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training replicate_temporary_calendar \
  --output experiments/challengers/412/replication.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_temporary_calendar_replication \
  --input experiments/challengers/412/replication.json --output experiments/challengers/412/audit.json
```

## Result

| Independent lineup | Anchor | Calendar | Gain |
| --- | ---: | ---: | ---: |
| Ordinary | 233 / 576 | 226 / 576 | −1.22 pp |
| Conservative | 204 / 576 | 205 / 576 | +0.17 pp |
| Pooled | 437 / 1,152 | 431 / 1,152 | −0.52 pp |

The four-turn profile changed 219 ordinary and 196 conservative games, so this is not a case where the proposed strategy rarely affected play. The paired-board 95% pooled interval was −2.17 to +1.13 percentage points. Neither lineup cleared the prespecified gain threshold. Ch411's positive calendar result did not replicate; close this profile without a prospective release screen. Robust Evolution 70 remains the published policy.
