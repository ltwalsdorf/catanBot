# Challenger 358: Learned same-turn follow-through

**Archived.** Learning the initial move with a learned one-action follow-up did not improve held wins. This is a conditional exact-prefix diagnostic, not a full-game policy result.

The first pass audited 1,152 source games over disjoint 72-board bands. The fixed three-choice plan found a follow-up disagreement in 10 ordinary and 7 strict fit menus, but only 4 and 4 held menus, below the gate of five. No terminal outcomes were opened. The expansion probed all 328 fit and 339 held legal menus in the same outcome-free census and froze a balanced, distinct-board follow-up-supported cohort of 32 fit and 24 held. All choice rules excluded certified wins. A follow-up that was unavailable, on another turn, or identical to the incumbent stayed with the incumbent. On held tapes the chosen policy used its learned follow-up 15 times in each regime.

The initial-action heads used identical architecture and features. One fit on continuations using the incumbent after the first move, the other used at most one frozen learned follow-up. Shared dice, deck and theft streams were reconstructed from the same first action and key before branching; unchanged continuations were only simulated once. The audit counted 904 actual complete terminal branches and 256 second-action edits across fit and held.

| Held regime | Incumbent | Default-label head | Response-label head with response | Response-label head without response | Default-label head with response |
|---|---:|---:|---:|---:|---:|
| Ordinary | 28/60 | 26/60 | 25/60 | 26/60 | 26/60 |
| Strict | 33/60 | 36/60 | 30/60 | 31/60 | 36/60 |

Learning with the second-action policy improved neither held regime, and removing the follow-up only recovered one win in each. No native screen or release. The training suite ran 1,254 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_successor_response_rank --output experiments/challengers/358/paired.json
python -m training train_supported_successor_response experiments/challengers/358/paired.json experiments/challengers/358/supported.json
python -m training audit_supported_successor_response experiments/challengers/358/paired.json experiments/challengers/358/supported.json experiments/challengers/358/supported.audit.json
```
