# Challenger 275: first free road toward a reachable port

The intervention starts after the first settlement is chosen and never changes the return road's policy. It compares the champion's first road with directions opening a valid port site within one or two additional paid roads. The geometry arm favors the shorter route, not any coastal road. The quality arm also scores port type, current and destination production, and an already-connected rival. Both keep the original road if the port opportunity does not compensate for a weaker existing score.

## Fitting and formal validation

Both fit regimes played Robust Evolution 70, Graph Imitation and Frozen Planning across all four focal seats and six orders. All eligible variants are ranked by ordinary and trade-resistant wins; the latter penalizes models that depend on easy net-card trades.

| Profile | Ordinary | Trade-resistant | Eligible |
|---|---:|---:|---|
| incumbent | 94/216 | 41/120 | Reference |
| weight-1.5-closest | 93/216 | 46/120 | False |
| weight-1.5-quality | 92/216 | 45/120 | False |
| weight-5-closest | 87/216 | 46/120 | False |
| weight-5-quality | 92/216 | 44/120 | False |


Formal total: 1,680 game instances across profiles, 0 unfinished.

**reject: no port-first profile cleared both fit conditions.** Public models and the release history remain unchanged.

## Early port access audit

Fresh matched games test the selected or frozen diagnostic weight. The audit counts direction changes, legal paths, realized port acquisition, and port usage separately. A path within two roads is measured at the first-road decision and can later be blocked. Early port access includes either setup site or a purchased settlement. The first-road-side count credits a paid port only if its own road network links it to the first settlement and not the second when the port is acquired. Ports used means an actual bank trade better than 4:1. All early measures use global turn 32 inclusive, about eight turns per player.

Ordinary: 96 paired complete games per arm, 0 matched cancellations.

| Profile | Wins | First road changed | Port path ≤2 paid roads | Port accessed | Paid port | Paid port via first side | Used port |
|---|---:|---:|---:|---:|---:|---:|---:|
| incumbent | 44 | 0 | 46 | 24 | 13 | 7 | 15 |
| weight-1.5-closest | 47 | 51 | 89 | 31 | 22 | 17 | 18 |
| weight-1.5-quality | 50 | 34 | 74 | 29 | 20 | 14 | 17 |

Strict: 96 paired complete games per arm, 0 matched cancellations.

| Profile | Wins | First road changed | Port path ≤2 paid roads | Port accessed | Paid port | Paid port via first side | Used port |
|---|---:|---:|---:|---:|---:|---:|---:|
| incumbent | 41 | 0 | 57 | 21 | 14 | 3 | 10 |
| weight-1.5-closest | 40 | 42 | 94 | 29 | 24 | 13 | 13 |
| weight-1.5-quality | 37 | 29 | 84 | 26 | 21 | 10 | 12 |

All first-settlement choices in the audit matched the incumbent. Native Play: 16 legal complete games over all human seats, 9 opening-road choices changed, and opponent hands stayed hidden.
Unit suite: 1,020 tests ran, one skipped.

.boards.json.gz SHA-256: `1c776120c5ea6492e82d77cb79cb6c148755b831579dd951876d79771b7ad523`.
.audit.json.gz SHA-256: `dde9dcd1037c0d9991e389c3fc05051f75817d3d8e732f55b65a52a8b3a460b1`.
.native.json SHA-256: `df0dcafbde27146cee4d13c2dcf4b9fa8a2b57c86701048f4575619a3bb1a906`.
