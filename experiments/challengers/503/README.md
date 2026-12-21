# Ch503: Transfer from first to repeated natural economic decisions

Train and compare ranking heads on the first and second occurrences of
paid road versus end turn or maritime exchange versus end turn. The two
positions must arise on distinct focal turns of the same natural incumbent
trajectory, in the same action direction, with legal point builds and
certified wins protected. Both positions come from play that remained
natural until the exact decision. This differs from Ch493/494's prefixes
with a deliberately changed opening action. The selected first menus are
conditioned on having a later repeat and therefore do not represent all
first-menu opportunities.

Fit first-only, repeat-only, pooled, and pooled-with-window-context heads.
The window head adds a repeat indicator and interactions with four
board-facing input features. Compare held terminal continuation wins at the
same edit counts; each menu starts separate paired future tapes and the
incumbent resumes play immediately after the one literal action choice.
These are diagnostic predictions on selected positions, not prospective
full-game win rates or a release qualification.

Two disjoint 60-board bands (52247000, 52249000), all seats and six rotated
orders of Robust Evolution 70, Graph Imitation, and Frozen Planning in both
ordinary and conservative markets. Select distinct boards per market:
six fit and five held per direction, with five fit and six held paired
terminal tapes per menu. Report first and repeated menu support out of all
natural source trajectories regardless of whether a trajectory was sampled.

```sh
python -m training train_natural_repeat_economic_rank --output experiments/challengers/503/paired.json
python -m training train_natural_repeat_economic_rank --output experiments/challengers/503/paired.json --audit
```

## Results

Second-occurrence support in the held fold, out of 240 natural sources per
market, was 171 maritime / 169 road in ordinary trading and 182 / 172 in
conservative trading. Both directions appeared on all 60 held boards per
market. The 48 fit menus and 40 held menus produced 960 paired terminal
continuations (480 tapes). Held conditional wins out of 60 per cell:

| Market and window | Natural | Always end | First head | Repeat head | Pooled | Pooled at equal edits | Window context |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary first | 20 | 24 | 20 | 21 | 20 | 20 | 20 |
| Ordinary repeat | 34 | 28 | 33 | 31 | 33 | 33 | 33 |
| Conservative first | 25 | 21 | 25 | 26 | 25 | 25 | 25 |
| Conservative repeat | 26 | 30 | 26 | 28 | 26 | 26 | 26 |

The context head made the same choices as the equal-budget pooled head in
all four cells. No consistently useful transfer or context benefit on this
sample; no prospective comparison or release.
