# Challenger 353: adaptive rollout allocation tied flat sampling

960 exact-incumbent source games yielded 48 fit and 32 held legal menus, split between purchase-versus-end and bank-versus-end. Use of a sign-invariant variance pilot moved the adaptive fit allocation from eight pairs per menu to five through twelve, while preserving 384 pairs per arm and equal per-menu weights. The pilot, fit, and held keys were distinct. Actual work was 384 pilot, 852 unique fit, and 512 held branches. Shared fit branches were simulated only once.

| Held opponents | Incumbent | Always end | Flat-budget rank | Adaptive-budget rank |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 75 | 69 | 75 | 75 |
| Conservative | 36 | 41 | 36 | 36 |

Each row represents 128 continuations per arm. The rankers each edited three ordinary menus, disagreeing on two, and neither edited any conservative menus. Held squared effect error was 0.03725 flat versus 0.03445 adaptive against ordinary traders, and 0.03111 versus 0.03164 against conservative traders. Neither produced a win gain or passed the diagnostic. No native challenger or release.

The independent audit verifies exact per-cell budget, manifest and stage-key disjointness, the pilot-only allocation, and exact reconstruction of both models and held results. The full suite ran 1,240 tests with one skip.
