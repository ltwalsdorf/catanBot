# Ch446: Build now, invest, or wait

Ch445 found no eligible overlooked point builds under its protected filters, but broad support for natural city and settlement choices. Here, the fixed natural build stays in slot 0, the strongest eligible nonpoint paid move in slot 1, and end turn in slot 2. Fitting menus come only from Ch445's outcome-free archived census. Held-out menus come from new boards against the same opponents and both trading styles. Selection is deterministic, board-distinct per trading style, and balanced across point family.

Compare point-trained shared logistic utility with point-trained ridge, equal-edit ridge, the untouched Ch444 economic-menu logistic model, and equal-edit decisions from that older model. Include fixed build, paid alternative and wait on the same terminal chance tapes. Only fitting outcomes set coefficients. Gate on both trader styles, decision diversity at equal edit counts, and no losses versus the natural build in either tape half or either construction family. These are conditional continuations; no selected model is eligible for release without new whole-game validation.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_point_delay_rank --output experiments/challengers/446/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_point_delay_rank --input experiments/challengers/446/paired.json --output experiments/challengers/446/audit.json
```

## Result

36 fitting menus from Ch445, 32 held menus from 54 new boards, and 1,416 total terminal continuations. The held census found natural city choices on 47 ordinary and 51 conservative boards, and natural settlement choices on 53 and 52. The point-focused head differed from equal-edit ridge on two held menus per style, and from the equal-edit donor on eight per style.

| Held chooser | Ordinary wins / 128 | Conservative wins / 128 |
|---|---:|---:|
| Natural build | 86 | 69 |
| Always the nonpoint paid move | 74 | 66 |
| Always wait | 72 | 53 |
| Point ridge | 85 | 69 |
| Equal-edit point ridge | 85 | 68 |
| Economic donor | 85 | 62 |
| Equal-edit economic donor | 85 | 67 |
| Point logistic | 84 | 69 |

Neither the fitted point policy nor the transferred economic policy improved over the natural build on both panels. There is no advancement or release. These are matched terminal continuations from sampled decisions, not full-game policy effects.
