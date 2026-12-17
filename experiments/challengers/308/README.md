# Challenger 308: does a move's value depend on who follows it up?

**Archived, not released.** No new playing model. The exact incumbent supplies the source positions and baseline first move. A frozen cross-family project proposer supplies the alternate. At the same position, each first move is run with two focal continuations: Robust Evolution 70 and Winning Offer 55. The alternative settings are applied only after the first move is resolved, to the same actor with its existing observations. Rivals never switch. Both arms protect existing winning certificates and share the same future dice, development deck, and theft seeds.

On 36 fresh boards with four seats and both ordinary and conservative opponents, 288 source trajectories produced 110 decision positions and 1,760 complete branches. Orders and project assignments were balanced. Results below are deltas for making the proposed move rather than the incumbent move, not win rates of the two models.

| Rival trading | Continuations per first move and policy | Robust follow-up | Winning Offer follow-up |
| --- | ---: | ---: | ---: |
| Ordinary | 216 | −12 wins | −12 wins |
| Conservative | 224 | +1 win | −4 wins |
| Pooled | 440 | −11 wins | −16 wins |

Changing the follow-up shifted the move's relative win rate by −1.14 percentage points pooled (board-clustered 95% interval −4.84 to +2.92). Neither follow-up produced replicated positive effects across settings and future tape halves. Only four positions had opposite nonzero effects across continuations; 65 had exactly the same net wins. Across both trading regimes the proposal increased early maritime conversions and reduced early point constructions under both continuations. The diagnostics do not establish that this weaker construction cadence caused the lower win rates. No weights fit on this block, no release evaluation, and no changes to the deployed model.

Replay:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training diagnose_focal_continuation --output experiments/challengers/308/focal-continuation.json
OPENBLAS_NUM_THREADS=1 python -m training audit_focal_continuation experiments/challengers/308/focal-continuation.json experiments/challengers/308/focal-continuation.audit.json
```

Board allocation, shared tape structure, terminal totals and hashes reproduced. Full suite: 1,094 tests, one skipped.
