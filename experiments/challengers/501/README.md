# Ch501: Competing public point milestones

Test whether a small auxiliary label for winning the next point race gives a
useful new ranking signal for actual legal economic choices. The menus and
features come from the same protected natural/score pair used for Ch442. The
starting points are fixed at the decision and use each player's own public
score. For 12 table turns after the decision, record which side first gains
two public points: the focal player, any rival, or a simultaneous tie. If no
milestone is reached, including an early finish with no event, record censoring.
The auxiliary signal is signed and discounted by delay; ties and censored cases
add zero. It contributes at most 0.30 to each terminal label, so a win remains
more valuable than a loss. Both heads see only the original legal action and
visible observation features, not future scores. This is first passage to a
competing early milestone rather than Ch442's end-of-game clock or Ch469's
two sampled point levels from buy-versus-wait decisions.

Use 48 boards per fold (52047000 and 52049000), all seats, six balanced exact
incumbent / Graph Imitation / Frozen Planning rival orders, and both markets.
Select 16 fit and 12 held menus per market without inspecting their outcomes.
Each fit menu receives six matched tapes; each held menu receives eight.
Terminal-only and auxiliary heads share data, features, regularization and
switch threshold. The equal-edit control selects the most favorable terminal
head margins at the auxiliary head's held edit budget. All reported win counts
are conditional matched continuations with just one move changed, not
prospective full-game win rates. Hold outcomes never enter fitting.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_point_passage_rank --output experiments/challengers/501/paired.json
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_point_passage_rank --output experiments/challengers/501/paired.json --audit
```

## Results

Every fold/market had eligible games on all 48 boards. The 32 fitted and 24
held menus produced 768 conditional terminal continuations. Held wins out of
96 matched tapes per market:

| Market | Natural | Always alternate | Binary head | Binary at equal edits | Passage head |
|---|---:|---:|---:|---:|---:|
| Ordinary | 45 | 48 | 48 | 47 | 47 |
| Conservative | 45 | 48 | 45 | 45 | 45 |

The passage head chose the same three ordinary and four conservative menus
as its equal-edit control. The auxiliary target changed no held ranking
decisions at the matched edit budget. No prospective comparison or release.
