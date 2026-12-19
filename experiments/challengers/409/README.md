# Challenger 409: Do move rankings transfer to the incumbent mirror?

Collect actual legal economic menus from Robust Evolution 70 in four settings: mixed opponents (exact incumbent, Graph Imitation, and Frozen Planning) or three copies of the exact incumbent, each with and without conservative trading wrappers. Seat and opponent order are balanced in the census. Mixed and mirror trajectories evolve naturally and therefore have *different source positions*. The experiment measures transfer across both menu and opponent distributions; it is not a controlled estimate of the effect of replacing future opponents at a fixed state.

Each case compares the incumbent's actual move to its top-scored legal alternative from another action family. Capture skips locked plans and protected finishes. A fit-only coverage rule identifies the two move directions with broadest common board support, then uses the same directions on untouched boards. Labels match each move pair on identical resampled future dice and hidden draws, with the same native continuation policies until a terminal game result. Each scheduled fold uses different maps and one case per sampled source trajectory; group quotas seek coverage across seats and orders.

Compare a mixed-only head, a mirror-only head, and a half-mixed/half-mirror head on the same case budget, sharing public successor features and ridge settings. Also compare always switching and a fit-only direction-average rule. Terminal continuation wins are diagnostic and are not a prospective release benchmark.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_mirror_menu_transfer \
  --output experiments/challengers/409/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_mirror_menu_transfer \
  --input experiments/challengers/409/paired.json --output experiments/challengers/409/audit.json
```

## Result

Fit selected bank trade → end turn and buy development card → end turn. There were 768 source games in each fold (48 boards), 112 fit menus and 96 held menus, and 1,024 paired terminal continuations (2,048 games).

| Held native lineup | Incumbent | Always switch | Direction mean | Fit mixed | Fit mirror | Fit balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed, ordinary | 55 | 57 | 55 | 55 | 55 | 60 |
| Mixed, conservative | 42 | 42 | 42 | 41 | 42 | 43 |
| Mirror, ordinary | 31 | 39 | 38 | 38 | 31 | 32 |
| Mirror, conservative | 27 | 31 | 27 | 23 | 27 | 26 |

Each entry is focal wins out of 144 matched terminal continuations, from 24 menus with six tapes each. Balanced fitting was stronger on mixed ordinary games but was no better than the simple direction mean on the ordinary mirror, and lost one continuation in the conservative mirror. The two specialist heads disagreed on 8, 12, 12, and 12 held menus, respectively. This is insufficient for a full-game policy screen. No release.
