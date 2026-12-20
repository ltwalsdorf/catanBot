# Challenger 459: Train on positions reached from different openings

Recent experiments selected alternate moves in states created entirely by the incumbent. This diagnostic changes the training-state distribution. On one source cohort Graph Imitation chooses the focal bot’s first settlement and adjacent road, using only the acting seat's normal view. Robust Evolution 70 makes the second placement and all game decisions after that. The natural cohort uses Robust Evolution 70 from the start. The alternate cohort supplies labels only if the first placement pair actually diverged. The incumbent observes the actual trajectory in both cohorts. The opponent trio is unchanged.

At protected 4–7 VP main-phase states, preserve the actual incumbent choice and compare it with a distinct, legal road, development purchase, maritime exchange or end-turn action from a different family. Exclude directly funded point builds, unequal projected points, threats at nine points and certified wins. Match complete terminal continuation labels on controlled random futures. Exact replays use the same executed opening, public observations and live legal options.

Use 48 boards per fold, four seats and six opponent orders with ordinary and stricter traders. The diagnostic holds out boards across all source cohorts; within each rule style only one selected menu may come from a board. The fit heads have equal budget: an all-incumbent cohort and a half-incumbent, half-Graph-opening cohort, both fitting the same compact ridge on paired win differences. Neither head gets the teacher's identity as a feature. The held analysis includes an equal-edit control. It reports simulated outcomes from selected decision states, not whole-game performance or Graph's strength as an opening policy.

```sh
python -m training train_graph_opening_state_mix_rank --output experiments/challengers/459/paired.json
python -m training audit_graph_opening_state_mix_rank --input experiments/challengers/459/paired.json --output experiments/challengers/459/paired.audit.json
```

## Results

- Fit ordinary, natural opening: 0/192 changed first placement pairs; 48/48 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 24 / 22 / 26 / 26 / 23 out of 72 matched terminal tapes. Mixed fit edited 2 menus and differed from the equal-edit control in 4.
- Fit ordinary, Graph opening: 119/192 changed first placement pairs; 45/45 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 17 / 19 / 18 / 18 / 18 out of 72 matched terminal tapes. Mixed fit edited 1 menus and differed from the equal-edit control in 2.
- Fit strict, natural opening: 0/192 changed first placement pairs; 48/48 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 33 / 27 / 33 / 33 / 33 out of 72 matched terminal tapes. Mixed fit edited 2 menus and differed from the equal-edit control in 4.
- Fit strict, Graph opening: 119/192 changed first placement pairs; 46/43 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 21 / 18 / 19 / 17 / 23 out of 72 matched terminal tapes. Mixed fit edited 4 menus and differed from the equal-edit control in 4.
- Hold ordinary, natural opening: 0/192 changed first placement pairs; 48/48 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 19 / 16 / 20 / 20 / 19 out of 48 matched terminal tapes. Mixed fit edited 1 menus and differed from the equal-edit control in 2.
- Hold ordinary, Graph opening: 115/192 changed first placement pairs; 46/46 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 11 / 10 / 9 / 9 / 12 out of 48 matched terminal tapes. Mixed fit edited 3 menus and differed from the equal-edit control in 2.
- Hold strict, natural opening: 0/192 changed first placement pairs; 48/48 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 10 / 8 / 8 / 8 / 8 out of 48 matched terminal tapes. Mixed fit edited 2 menus and differed from the equal-edit control in 0.
- Hold strict, Graph opening: 115/192 changed first placement pairs; 47/42 covered boards at 4–5/6–7 VP.
  Natural / fixed alternative / incumbent-only fit / equal-edit / mixed fit: 18 / 20 / 16 / 18 / 18 out of 48 matched terminal tapes. Mixed fit edited 0 menus and differed from the equal-edit control in 0.

Decision: No advancement from diagnostic. No changes to the live site.
