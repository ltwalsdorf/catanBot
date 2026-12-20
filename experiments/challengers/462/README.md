# Challenger 462: Replay and pool fitting examples across experiments

Earlier runs trained a small ranker on one brief corpus at a time. This study uses the reproducible **fit partitions only** from Challengers 455, 456, 458, 459, and 460. They include multi-choice economic menus, immediate post-exchange decisions and trajectories reached from alternate first placements. Recreate each actual source position, check the exact incumbent move and candidate legality, and re-encode all actions with one shared public-view feature set. Keep only the recorded terminal win differences; auxiliary labels and committed follow-up actions are not pooled. Original report and fit-file hashes, engine, champion, and Graph opponent are pinned. No archival held labels are loaded.

Compare three compact ridge rankers on fresh, protected cross-family economic decisions. One trains on the fresh fitting set alone, one assigns equal total weight to every menu across all data, and one assigns half the weight to new menus and half across equally weighted studies. Within a menu, two archived alternatives split its weight rather than counting as two independent source positions. Each fit sees exactly the same public feature schema. The held comparison includes edit-budget-matched controls.

Fresh fit and hold use disjoint 60-board bands, four seats, all six opponent orders and ordinary/strict markets. The actual rivals are Robust Evolution 70, Graph Imitation and Frozen Planning. Do not use these conditional terminal branches as prospective full-game win rates. The audit re-encodes all original states, replays representative archived and new terminal branches, and refits independently from pinned data.

```sh
python -m training train_replayed_economic_corpus_rank --output experiments/challengers/462/paired.json
python -m training audit_replayed_economic_corpus_rank --input experiments/challengers/462/paired.json --output experiments/challengers/462/paired.audit.json
```

## Results

Archive fit menus/contrasts by study: {'455': {'menus': 32, 'contrasts': 64}, '456': {'menus': 32, 'contrasts': 64}, '458': {'menus': 32, 'contrasts': 32}, '459': {'menus': 48, 'contrasts': 48}, '460': {'menus': 32, 'contrasts': 32}}
- Fit, ordinary: 60/60 covered boards at 4–5/6–7 VP.
  Natural / alternative / local / pooled / matched local / matched pooled / balanced pooled wins: 53 / 46 / 54 / 53 / 53 / 53 / 53 out of 96. Balanced pooled edits 0 menus, disagreeing with matched local/pooled on 0/0 menus.
- Fit, strict: 60/60 covered boards at 4–5/6–7 VP.
  Natural / alternative / local / pooled / matched local / matched pooled / balanced pooled wins: 50 / 44 / 51 / 50 / 50 / 50 / 50 out of 96. Balanced pooled edits 0 menus, disagreeing with matched local/pooled on 0/0 menus.
- Hold, ordinary: 60/59 covered boards at 4–5/6–7 VP.
  Natural / alternative / local / pooled / matched local / matched pooled / balanced pooled wins: 63 / 63 / 63 / 62 / 63 / 63 / 63 out of 96. Balanced pooled edits 0 menus, disagreeing with matched local/pooled on 0/0 menus.
- Hold, strict: 60/60 covered boards at 4–5/6–7 VP.
  Natural / alternative / local / pooled / matched local / matched pooled / balanced pooled wins: 35 / 39 / 36 / 35 / 35 / 35 / 35 out of 96. Balanced pooled edits 0 menus, disagreeing with matched local/pooled on 0/0 menus.

Decision: No advancement from diagnostic. Current site unchanged.
