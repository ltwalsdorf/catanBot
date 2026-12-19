# Challenger 413: public afterstate diversity at equal shortlist size

Compare two ways to nominate two alternatives to the incumbent's actual *paid* economic move. Both alternatives come from the same other family on the same legal menu: point construction, road construction, or exchange. Both shortlists keep the highest-scored alternative. The score shortlist fills its second slot with the highest-ranked distinct endpoint. The diversity shortlist fills its second slot with the endpoint furthest from the top choice under bounded, scaled public features (production, accessible sites, card mix, bank rates, and funded recipes). The three alternatives must be distinct and close enough to the incumbent's heuristic score to clear a common quality floor. Exact winning plans remain with the incumbent.

The outcome-free source census retains the first qualifying opportunity per search bucket (build or exchange) on actual incumbent trajectories. Selection requires independent boards and identical case quotas across both buckets and both trade regimes. Each comparison fits the same ridge architecture using two candidates per case and the same paired terminal-rollout budget. Each can abstain. The same incumbent and common tapes label all three alternatives; different RNG worlds or opponent mixtures cannot explain a within-case difference. The held test checks actual use of the diverse slot, comparison against simple fixed moves, and agreement across disjoint tape halves. This is a terminal-continuation diagnostic, not a release test.

Fit: 96 board seeds. Held: 96 disjoint board seeds. All four focal seats and six rival orders; exact Robust Evolution 70, Graph Imitation, and Frozen Planning, with ordinary and conservative trading conditions.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_endpoint_shortlist \
  --output experiments/challengers/413/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_endpoint_shortlist \
  --input experiments/challengers/413/paired.json --output experiments/challengers/413/audit.json
```

## Result

The fit and held censuses each followed 768 actual games. Held exchange opportunities covered 95 ordinary and 96 conservative boards; build opportunities covered 52 and 49. The fixed sampling scheme yielded 48 fit and 40 held menus, 432 matched tapes, and 1,728 terminal branches.

| Held lineup | Incumbent | Top | Runner-up | Diverse | Score ranker | Diversity ranker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 47 | 48 | 43 | 44 | 44 | 45 |
| Conservative | 42 | 42 | 33 | 36 | 44 | 45 |

Counts are wins out of 120 matched continuations per lineup. The learned diversity shortlist used its diverse slot once in ordinary and never in conservative. The two heads disagreed on only three and two held decisions. A one-win difference between heads is not evidence that the diverse slot improves play; the diversity head also lost ground against the incumbent in ordinary games. No full-game screen or release.
