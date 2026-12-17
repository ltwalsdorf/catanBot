# Challenger 316: Incoming trade response ranking

**Disposition: archive only; no release.**

Compare actual legal incoming responses, with the exact incumbent reply versus a legal accept or reject. An incumbent counter is taken literally; no premium offer is generated or assumed payable by the rival. The original offer must be payable by the focal responder. Exclude certified finishes and positions at nine visible points or higher.

Run an outcome-free census before terminal labels. Up to two directions are picked using fit coverage only and require independent holdout coverage in both trading groups. Panels use 36 fit and 36 disjoint held boards, all seats, balanced orders and the exact incumbent, Graph Imitation and Frozen Planning as rivals. The original proposal stays real in each matched branch. The simulator revalidates both selected moves; legal counters carry their actual terms.

The compact feature set uses price, card counts and public scores. The richer model adds conditional recipe deficits, inventory and discard exposure, replacement cost from public production, bank rates, and publicly inferable maker-side costs. These features do not assume a deal will close, and do not use an opponent’s hidden resources. Both feature sets train on the same six matched futures per state. Closure is diagnostic only; terminal wins are the target.

| Direction | Fit ordinary | Fit strict | Held ordinary | Held strict |
|---|---:|---:|---:|---:|
| accept>reject | 119 | 129 | 117 | 135 |
| reject>accept | 142 | 144 | 141 | 144 |
| counter>accept | 138 | 142 | 139 | 142 |

The audit reproduced 1,344 complete branches. These are conditional outcomes, not game-level win rates.

| Fold | Trading | Paired futures | Incumbent | Always alternate | Compact | Trade context |
|---|---|---:|---:|---:|---:|---:|
| fit | ordinary | 192 | 74 | 70 | 77 | 79 |
| fit | strict | 192 | 70 | 66 | 74 | 76 |
| hold | ordinary | 144 | 63 | 51 | 59 | 59 |
| hold | strict | 144 | 46 | 48 | 46 | 47 |

A closure counts only a confirmed trade involving the focal player before the initial negotiation exits.

| Trading | Direction | Pairs | Incumbent closures | Alternate closures |
|---|---|---:|---:|---:|
| ordinary | accept>reject | 0 | 0 | 0 |
| ordinary | reject>accept | 72 | 0 | 36 |
| ordinary | counter>accept | 72 | 18 | 72 |
| strict | accept>reject | 0 | 0 | 0 |
| strict | reject>accept | 72 | 0 | 48 |
| strict | counter>accept | 72 | 6 | 72 |

Reproduce from the pinned base with the new training files applied:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_incoming_response_rank --output experiments/challengers/316/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_incoming_response_rank experiments/challengers/316/paired.json experiments/challengers/316/audit.json
```
