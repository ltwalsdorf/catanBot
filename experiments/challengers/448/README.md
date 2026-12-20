# Ch448: Share learning across three-action decision menus

Reuse only the fit labels from Ch444, Ch446 and Ch447. Ch446's natural point-build menus receive half the loss weight; Ch444's mixed paid menus and Ch447's pre-point menus receive one quarter each. Within each source, ordinary and conservative traders get equal weight, then menus and comparisons get equal weight. The terminal target is the matched chance-tape win difference. All use the same public action-contrast features and a shared, fit-only scaling.

Compare local point and pre-point heads with one completely pooled ridge and a partially pooled model that learns a regularized domain deviation. On untouched natural prefixes, compare the three arms at their fixed threshold, plus local and shared heads at the partially pooled head's edit budget in each trading style and family. Both families and every trading style keep the actual champion, Graph and Frozen as rivals. Protect certificate decisions and near wins. The archive contains untouched conditional terminal continuations, not prospective whole-game estimates.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_shared_triad_rank --output experiments/challengers/448/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_shared_triad_rank --input experiments/challengers/448/paired.json --output experiments/challengers/448/audit.json
```

## Result

108 fit menus from the three immutable archives. On 60 untouched boards, both menu domains had coverage on all boards in each trading style; the balanced label panel used 40 menus, 320 matched chance tapes, and 960 terminal continuations.

| Held panel | Natural | Local | Equal-edit local | Shared | Equal-edit shared | Partially pooled |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary point / 80 | 22 | 21 | 21 | 21 | 21 | 21 |
| Ordinary economy / 80 | 44 | 40 | 43 | 45 | 45 | 43 |
| Conservative point / 80 | 39 | 38 | 38 | 38 | 38 | 38 |
| Conservative economy / 80 | 38 | 35 | 38 | 38 | 35 | 38 |

Partial pooling made four ordinary and six conservative edits, but it made exactly the same decisions as the equal-edit local control on all 40 menus. It did not improve over natural play in either trading style. No prospective validation or release.
