# Ch482: canonical economic ranker with leave-donor stability

Replay Ch455, Ch479 and Ch480 fit-only prefixes against the exact same incumbent. Assert pinned bytes, natural and alternate move legality, and seed partitioning. Recompute one compact actor-visible feature map across the archives: relative incumbent score, known resource/point payment, remaining recipe deficits, legal settlement access and action family. Drop donor-specific forecast features and auxiliary targets. A triad contributes two natural-versus-other paired terminal contrasts at half row weight. Equalize total fitting weight by source and market. The local head sees only new fit menus; the pooled head also sees donor contrasts. The stable variant requires the pooled threshold and positive predicted gain after separately leaving out each old donor. An equal-edit control spends the same edit budget by the local head's ordering.

Fresh menus are ordinary natural choices among road/bank/buy/wait with a different legal action kind, no immediate point action, and no certified finish. The fresh board bands and the old, fitting-only files are disjoint. Held labels come from exact matched terminal continuations, not a full-game win-rate comparison. No prior held file is used.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_canonical_donor_stability --output experiments/challengers/482/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_canonical_donor_stability --input experiments/challengers/482/paired.json --output experiments/challengers/482/audit.json
```

The three archives replayed 120 contrasts on 71 distinct boards. Each fresh fold used 66 boards and 528 source games. The 36 fit and 28 held menus produced 1,024 terminal branches. Held natural/fixed/local/equal-edit/pooled/stable tallies were 48/54/52/50/49/49 ordinary and 38/35/37/38/38/38 conservative, out of 112 conditional tapes each. Stable selected one ordinary change and no conservative change, identical to the unfiltered pooled head. No prospective comparison or release. Audit replayed every donor prefix and four matched terminal menus on top of refitting and recounting the archive. Full suite: 1,568 tests, one skip.
