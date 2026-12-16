# Challenger 276: follow through on an early port route

Kept the same initial road rule in each matched pair, then tested a small incentive to finish a useful port route while it can still be reached. The new layer can redirect a road, prefer a nearby port settlement over a similarly scored site, or spend a road before ending only if the current hand can also pay for the settlement. It does not override a city, card, trade or winning certificate. The window closes after global turn 36; existing equal-or-better port access, low production and blocked paths veto the edit.

## Fitting and recorded validation

The real incumbent, Graph Imitation and Frozen Planning played on matched boards across all four focal seats and all six rival orders. To advance, a follow-through profile had to beat the exact incumbent and improve over its own opening-only counterpart.

| Profile | Ordinary | Trade-resistant | Ordinary change vs matched opening | Eligible |
|---|---:|---:|---:|---|
| incumbent | 86/216 | 41/120 | Reference | Reference |
| closest-opening | 91/216 | 40/120 | +0.00 pp | False |
| closest-follow | 94/216 | 41/120 | +1.39 pp | True |
| quality-opening | 86/216 | 39/120 | +0.00 pp | False |
| quality-follow | 88/216 | 40/120 | +0.93 pp | False |

- screen: 177/432 vs 178/432, -0.23 pp (paired 95% interval [-3.67 pp, +3.21 pp]).
- conservative: 47/144 vs 55/144, -5.56 pp (paired 95% interval [-9.97 pp, -1.14 pp]).

Formal sample: 2,832 game instances across profiles; 0 unfinished.

**reject: champion screen.** No public model or result was changed.

## Independent port-access audit

Each frozen pair took the same first road on every clean audited board. The fresh audit counted paid road/settlement edits and realized port use, not only theoretical paths. Port measures end at global turn 32, approximately eight own turns. First-side acquisition requires a paid port connected to the first settlement but not to the second when built.

Ordinary: 96 matched complete games per arm, 0 paired cancellations.

| Profile | Wins | Follow edits | Any port accessed | Paid port | Paid port via first side | Used port |
|---|---:|---:|---:|---:|---:|---:|
| closest-follow | 35 | 11 | 35 | 24 | 20 | 15 |
| closest-opening | 35 | 0 | 32 | 20 | 16 | 12 |
| incumbent | 36 | 0 | 25 | 14 | 9 | 13 |

Strict: 96 matched complete games per arm, 0 paired cancellations.

| Profile | Wins | Follow edits | Any port accessed | Paid port | Paid port via first side | Used port |
|---|---:|---:|---:|---:|---:|---:|
| closest-follow | 33 | 9 | 29 | 22 | 13 | 11 |
| closest-opening | 32 | 0 | 26 | 19 | 10 | 11 |
| incumbent | 33 | 0 | 23 | 14 | 4 | 11 |

Native Play: 16 legal games across all human seats with hidden hands intact; 6 first-road edits and 2 follow edits. Unit suite: 1,023 ran with one skip.

.boards.json.gz SHA-256: `a1e901690c08c1b05273dd3ebffd7fda997aecbec764390dd2d5d058a8b3bc12`.
.audit.json.gz SHA-256: `3050f4557604b8686526792a9571280b594f64b25bcc38dddc5887c272d4392e`.
.native.json SHA-256: `9d82f42422843e211f6b85efbe61c2a9fcf36246844affc0c1abb7177bf31e49`.
