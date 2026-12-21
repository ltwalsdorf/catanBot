# Ch505: Choosing between competing mature development cards

Compare the cheapest learned ranking extensions at an actual incumbent
post-roll development-card decision with another legal card family. Playing
one card consumes that turn's development-card slot; this is a choice between
two eligible plays rather than the earlier card-versus-paid-build or
knight-versus-wait tests. Preserve certified wins, legal targets, maturation
and the one-card-per-turn rule. Nominate the best-scored literal alternate
from another card family before observing any outcomes. Both plays use the
incumbent for all follow-up actions.

The plain contrast encodes score, hand size, timing, action families and
incumbent score gap. The age head adds contrast in the stock and oldest age
of eligible cards. The progress head additionally contrasts visible point
purchases affordable after deterministic card payments or public Monopoly
receipt, public Largest Army state, and a two-road distance proxy. Road
distance is not a proof that the award is reachable; Knight theft and
unknown later draws are never used as features. Compare the progress head
with both plain and age heads at the same held edit count.

Two disjoint 72-board folds (52447000 and 52449000), all four focal seats,
six rotated exact incumbent / Graph Imitation / Frozen Planning orders, and
ordinary and conservative trading. Require 16 fit and 12 held menus per
market on distinct boards, with six fit and eight held independent matched
terminal tapes per position. Outcomes are conditional one-action
continuations, not prospective full-game win rates.

```sh
python -m training train_competing_mature_development_rank --output experiments/challengers/505/paired.json
python -m training train_competing_mature_development_rank --output experiments/challengers/505/paired.json --audit
```

## Results

Competing legal card families occurred in 32/288 ordinary and 35/288
conservative natural trajectories at fit, and 34/288 and 38/288 at hold.
Held coverage was 24 ordinary and 28 conservative boards. The 32 fit and
24 held menus yielded 384 paired tapes and 768 terminal continuations.
Held conditional wins out of 96 tapes per market:

| Market | Natural | Always alternate | Plain | Age | Equal-edit plain | Equal-edit age | Progress |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 53 | 53 | 53 | 54 | 52 | 52 | 52 |
| Conservative | 64 | 66 | 63 | 66 | 63 | 65 | 63 |

The progress head chose exactly the equal-edit plain arm in both markets.
In the conservative lineup it changed two choices from the equal-edit age
arm without recovering more wins. No prospective test or release.
