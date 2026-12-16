# Challenger 273: competition-aware road/deck switching

The planner only reconsidered a road or development-card purchase when both were legal and affordable. The score compared the best unconnected one-road settlement option with the best already-connected option. The matched controls valued the same destinations but did not discount them for direct or one-road rival access. The construction test excludes fully deployed settlement stocks, preserves existing win certificates and first-time Longest Road capture, and skips near-terminal positions.

## Fit and validation

Every matched board used all four focal seats and rotated the six orders of Robust Evolution 70, Graph Imitation, and Frozen Planning. Changes had to improve over the incumbent and the matching weight without competition discounts; the trade-resistant fit could veto the result.

| Profile | Ordinary | Trade-resistant | Ordinary gain over matched control | Eligible |
|---|---:|---:|---:|---|
| incumbent | 92/216 | 44/120 | Reference | Reference |
| weight-1.2-uncontested | 92/216 | 44/120 | +0.00 pp | False |
| weight-1.2-contested | 92/216 | 44/120 | +0.00 pp | False |
| weight-2.6-uncontested | 93/216 | 44/120 | +0.00 pp | False |
| weight-2.6-contested | 93/216 | 44/120 | +0.00 pp | False |


**Not released: no profile met the paired fit gate.** The live catalog and dashboard were left untouched.

Formal sample: 1,680 game instances across the profiled policies and their matched controls.

## Independent behavioral audit

The frozen selected or best diagnostic weight and its nominal control were run on disjoint boards alongside the incumbent. Supported decisions include both a playable road and a playable development purchase and are counted on each policy's own trajectory. These are descriptive counts, not extra model-selection games.

Ordinary: 72 complete matched games per profile, with 0 matched cancellations.

| Profile | Wins | Supported decisions | Swaps | Roads | Dev buys |
|---|---:|---:|---:|---:|---:|
| incumbent | 29 | 0 | 0 | 605 | 359 |
| weight-2.6-contested | 29 | 19 | 1 | 605 | 359 |
| weight-2.6-uncontested | 29 | 19 | 0 | 605 | 359 |

Strict: 72 complete matched games per profile, with 0 matched cancellations.

| Profile | Wins | Supported decisions | Swaps | Roads | Dev buys |
|---|---:|---:|---:|---:|---:|
| incumbent | 26 | 0 | 0 | 603 | 393 |
| weight-2.6-contested | 26 | 21 | 0 | 603 | 393 |
| weight-2.6-uncontested | 26 | 21 | 0 | 603 | 393 |

Native Play interface: 16 completed games over all human seats, opponents’ hidden cards remained private, and all verified bot moves were legal. Candidate scored 2 choices and swapped 0.
Test suite: 1,015 tests ran, one skipped, no failures.

.boards.json.gz SHA-256: `34655224d7f44498158e9469563dfec7958c7560554498d2d8356b527e288609`.
.audit.json.gz SHA-256: `63342bd01bb9b1773e7b1533a14765e08a7ddb2e23222934ee9075e34138a271`.
.native.json SHA-256: `7090eb02b278ce1fbc13b5fa618dc0190b76698360cffbd6254507052733d366`.
