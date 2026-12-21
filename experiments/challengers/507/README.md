# Ch507: Keep the first road useful after the second draft pick

At the exact incumbent's first setup road, keep its settlement and compare
the natural road with the highest-scored other legal edge. From a public
snapshot, identify five currently legal hypothetical second settlements
with complementary production to the first. For each road, project public
settlement sites within two later paid roads, then remove sites on or next
to each hypothetical settlement. Discount remaining production overlap
with both settlements. The proposal is not a commitment to the five sites,
a prediction of rival drafts, or a change to the second settlement. A
hypothetical site already covered by the second placement is not counted
again as a future expansion option. No port bonus is built into the added
features.

Compare the plain head, the head with immediate frontier geometry, and the
head adding average and worst surviving geometry plus overlap rate across
scenarios. Hold terminal tapes and edit budget constant for ablations.
Unlike first-road port tests and the second-settlement package comparison,
this isolates forward-looking redundancy in first-road choices while keeping
the actual second setup choices natural.

60 fit and 60 held boards (52647000 and 52649000), all seats and six rotated
exact incumbent / Graph Imitation / Frozen Planning rival orders. Use both
ordinary and conservative markets, with 16 fit and 12 held menus per market
and six/eight matched tapes respectively. This is a paired suffix diagnostic
for learning, not a prospective promotion panel.

```sh
python -m training train_first_road_second_draft_overlap --output experiments/challengers/507/paired.json
python -m training train_first_road_second_draft_overlap --output experiments/challengers/507/paired.json --audit
```

## Results

All 240 natural source paths per market and fold exposed a legal alternative,
on all 60 boards. The 32 fit and 24 held menus yielded 384 paired tapes
and 768 terminal continuations.

| Held market (96 tapes) | Natural | Alternate | Plain | Geometry | Equal-edit plain | Equal-edit geometry | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 42 | 44 | 43 | 43 | 42 | 42 | 42 |
| Conservative | 37 | 29 | 38 | 38 | 36 | 36 | 38 |

Overlap changed two held decisions per market relative to equal-edit
geometry. The small conservative difference did not carry over to ordinary
trading, and neither beat the simpler geometry head. No prospective trial or
release.
