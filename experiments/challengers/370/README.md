# Challenger 370: Replicate the paid bank-trade proposal over whole games

**Archived.** The apparent advantage of always choosing the alternate in Challenger 369 did not replicate. No model was trained or released in this verification run.

On 108 fresh boards, both policies started from the opening, facing the exact incumbent, Graph Imitation, and Frozen Planning in both ordinary and strict trade regimes. Each board rotated the focal player through all four seats; six opponent orders were balanced. The exact incumbent played until its first eligible paid bank-trade versus road/purchase menu, using the unchanged Challenger 369 proposal and certificate checks. Then the paired branch took the legal alternate once and returned to the incumbent policy. Both branches shared the entire dice tape and common initial non-dice game randomness. Games without an eligible action counted unchanged in the full-game denominator.

| Regime | Incumbent | One substitution | Paired change | 95% board-level interval |
|---|---:|---:|---:|---:|
| Ordinary | 182/432 | 159/432 | −5.32 pp | −9.70 to −0.95 pp |
| Strict | 143/432 | 134/432 | −2.08 pp | −6.01 to +1.84 pp |

The substitution triggered in 351 ordinary and 341 strict games. Ordinary losses appeared in both balanced halves (−21 and −2 wins). This tests one frozen intervention, not all bank trades. The audit verified the board/seat/opponent schedule and exact paired summaries. The suite ran 1,286 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_paid_bank_once --output experiments/challengers/370/paired.json
python -m training audit_paid_bank_once experiments/challengers/370/paired.json experiments/challengers/370/audit.json
```
