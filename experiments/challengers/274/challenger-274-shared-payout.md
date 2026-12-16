# Challenger 274: shared payout capacity for construction

Tested four weight profiles scoring setup settlement, paid settlement, and city sites under shared-resource scarcity. A resource shortfall cancels all claims when multiple players are owed; a sole claimant can receive a partial payout. The same total can trigger multiple hexes, so claims are grouped by total and resource before applying the rule. The benchmark averages explicit scarcity scenarios rather than predicting unseen future stocks. Own-only controls charge the lost marginal income; full profiles also account for changes to visible rivals' payouts. Rare large adjustments are capped.

## Fitting and formal validation

Ordinary and trade-resistant pools used distinct boards, all four focal seats and all six orders of Robust Evolution 70, Graph Imitation and Frozen Planning.

| Profile | Ordinary | Trade-resistant | Gain over own-only counterpart | Eligible |
|---|---:|---:|---:|---|
| incumbent | 78/216 | 38/120 | Reference | Reference |
| weight-4-own-only | 79/216 | 38/120 | +0.00 pp | False |
| weight-4-externality | 78/216 | 38/120 | -0.46 pp | False |
| weight-9-own-only | 80/216 | 39/120 | +0.00 pp | False |
| weight-9-externality | 78/216 | 40/120 | -0.93 pp | False |


Formal total: 1,680 matched game instances across profiles, 0 unfinished.

**reject: no shared payout profile cleared locked fit controls.** No changes were made to the public bot list or dashboard.

## Independent behavioral audit

Changed candidate scores and differences in the realized opening positions are distinct measures. The audit used fresh boards for the frozen profile and matched own-only control; compared arms may arrive at their return settlement through different setup histories.

Ordinary: 72 complete matched games per arm, 0 paired cancellations.

| Profile | Wins | Site scores adjusted | Initial picks differ from incumbent | Return picks differ from incumbent |
|---|---:|---:|---:|---:|
| incumbent | 32 | 0 | 0 | 0 |
| weight-4-externality | 31 | 104 | 0 | 1 |
| weight-4-own-only | 30 | 107 | 1 | 2 |

Strict: 72 complete matched games per arm, 0 paired cancellations.

| Profile | Wins | Site scores adjusted | Initial picks differ from incumbent | Return picks differ from incumbent |
|---|---:|---:|---:|---:|
| incumbent | 24 | 0 | 0 | 0 |
| weight-4-externality | 24 | 106 | 0 | 0 |
| weight-4-own-only | 23 | 103 | 1 | 2 |

Native Play: 16 full games spanning all human seats with hidden hands and legal actions checked; 26 candidate site scores were affected. Unit suite: 1,018 tests, one skipped.

.boards.json.gz SHA-256: `320e1475d178f05f1c9871e305d960db0f163132a2cad45d9bf6f4b047639da6`.
.audit.json.gz SHA-256: `a69dcd37b1254e3a86bf36c4c9612fd432d41531006cba5c5a0a91c21f0c2e3b`.
.native.json SHA-256: `d7b230abf03d9b89b66e6b1a64202a7f99515be9baf834d5ad8257575145b7ba`.
