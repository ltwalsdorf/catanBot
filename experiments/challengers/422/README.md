# Challenger 422: exact paid two-road award package

Test committing two already affordable roads when the second road materially changes the scoring route. A challenger package either takes Longest Road on its second road, not on the first, or stretches an already-held lead from at most one edge to at least two, with the second road needed for that buffer. Both edges are board-legal in sequence and paid at the current resource cost without hypothetical bank trades or future draws. Cases with a certified or immediate win remain with the incumbent. A two-edge buffer is only a defined board feature, not a guarantee that a rival cannot overtake it.

Compare natural incumbent play, applying the package's first action then allowing incumbent play, and applying both legal actions before incumbent play. That first-only reference checks whether commitment is helpful rather than simply a better opening edge. This differs from earlier award runway scores or road-versus-buy projections: the award owner is recomputed on both exact funded board states. Comparison branches match future chance and contain the exact champion, Graph Imitation, and Frozen Planning in ordinary and conservative styles. Select each style's first qualifying games on distinct boards and keep fit and holdout bands disjoint. Only a paired-win improvement over both simpler references in each style, with at least six edits and no regressions in either tape half, can advance to prospective screening.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_exact_road_award_package --output experiments/challengers/422/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_exact_road_award_package --input experiments/challengers/422/paired.json --output experiments/challengers/422/audit.json
```

## Result

120 fit and 120 held boards each supplied 960 trajectories. A qualifying package was available in 99 ordinary and 90 conservative fit games and 118 ordinary and 89 conservative held games. The frozen sampling chose 32 fit and 24 held menus, with 272 matched tapes and 816 terminal branches.

| Held style | Anchor | First road only | Commit both roads | Learned selector |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 35/72 | 31/72 | 23/72 | 32/72 |
| Conservative | 25/72 | 27/72 | 23/72 | 25/72 |

The first action equaled the incumbent in three ordinary and six conservative menus. The learned selector applied the package in four menus per style; it failed to beat natural play or to reach the six-edit gate. Completing the award plan improved neither group's terminal win count. No broader screen, release, or Pages changes. The full suite ran 1,416 tests with one skip.
