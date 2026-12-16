# Challenger 262: Symmetric response-surface fitting

**Decision:** reject: no frozen profile passed disjoint selection. Incumbent: exact Robust Evolution 70. Published game rules: `classic-knight-preroll-v1`.

## What changed

Tested whether interpolation along a fitted direction is more stable than copying the best sampled profile. Four grouped axes cover draft/ports and coverage, city production versus road reserve, development cards versus Longest Road, and premium pricing/Monopoly timing. Four orthogonal Hadamard directions and their negatives query eight legal, unchanged-architecture policies. Each coordinate multiplies its weights in log space. The architecture, terminal certificates, winning-offer constraints, and hard trade defense stay pinned; no player information is added.

For each opposite pair, measure half its contrast in two order-balanced ordinary fitting blocks. Unfinished arms or disagreements between blocks cannot contribute; otherwise the smaller absolute ordinary effect must be at least 0.5 percentage points. The signed effect is weighted 80% with a 20% symmetric strict-trader contrast. Project into the four axes and normalize the step to 0.65 in coordinate space, or omit it if the gradient norm is below 0.0025. Lock this proposal and the best fitted corner (selected by clean ordinary + strict fitness) **before** disjoint selection. No test set was used to refit. Uncertainty is paired by board with all four focal seats and the same six rival rotations. Strict rivals refuse to pay a net card to accept, confirm, or counter. Neither strict results nor audits substitute for a formal release gate.

## Fit
| Panel | Games per arm | Wins by arm |
| --- | ---: | --- |
| fit | 192 | incumbent: 82, 0+: 79, 0-: 72, 1+: 83, 1-: 74, 2+: 76, 2-: 76, 3+: 84, 3-: 77 |
| fit_strict | 96 | incumbent: 41, 0+: 37, 0-: 36, 1+: 38, 1-: 39, 2+: 42, 2-: 32, 3+: 39, 3-: 36 |

Best sampled corner: `3+`.

- D0: halves +1.562%, +2.083%; strict +0.521%; admitted derivative +1.354%.
- D1: halves +1.562%, +3.125%; strict -0.521%; admitted derivative +1.146%.
- D2: halves +1.042%, -1.042%; strict +5.208%; admitted derivative +0.000%.
- D3: halves +2.083%, +1.562%; strict +1.562%; admitted derivative +1.562%.

Fitted step coordinates: `[0.558527, -0.186176, 0.128891, 0.243461]`.

## Disjoint selection and any reached gates
| Panel | Games per arm | Wins by arm |
| --- | ---: | --- |
| selection | 288 | incumbent: 122, fit-winner: 110, response-step: 119 |
| selection_strict | 144 | incumbent: 47, fit-winner: 53, response-step: 47 |

- `fit-winner`: ordinary -4.17% (paired 95% interval -9.20% to +0.87%); strict +4.17%.
- `response-step`: ordinary -1.04% (paired 95% interval -3.68% to +1.60%); strict +0.00%.

The fitted step closed nine of the sampled corner's twelve ordinary selection losses relative to the incumbent, but still fell three wins short of the incumbent and tied in strict games. Neither policy reached the formal screen. This comparison does not establish a repeatable advantage from fitting the slope.

Total: 3,888 completed games across fitting, selection and any reached gates. Challenger and control use matched natural dice/seed starts; gameplay can diverge. In the mixed regime opponents are the exact champion, Graph Imitation and Frozen Planning. Strict wraps those opponents; formal mirror uses three exact champions. Raw results contain one row per arm/board with four focal seats and no manual runtime patches.

## Runtime checks and independent audit
- Ordinary full-trajectory audit: `fit-winner` 20/48, `incumbent` 19/48, `response-step` 20/48.
- Strict full-trajectory audit: `fit-winner` 18/48, `incumbent` 18/48, `response-step` 17/48.
- Native Play request runner: 32 complete games across 2 frozen config(s), all model groups loaded as archived and legal selected actions verified; no opponent resource or development hand disclosure. This is not a live browser publish.
- Full suite: 979 tests, one skip.
- The audit reports distributional action counts, not causal action benefits. It did not influence selection or the gates.

Board trace SHA-256: `ddf834661dc112b12e30d7747eb7668a9847adb9c1ea858f7175cd23992736ed`  
Trajectory audit SHA-256: `05351a7360b7518614947b718e58453e7d847ff63768e10dd3b145fd1cf77ab3`  
Native smoke record SHA-256: `08ed190b4c8cbd9965c526acfb5e64bc5f21dae5ddf7a0d9ceb6e8c28dcade54`
