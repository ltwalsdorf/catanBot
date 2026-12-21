# 477: Spend or reserve a Road Building card

When the actual incumbent would play its Road Building card or end the
turn, compare those legal choices. The alternate may either bring forward
the card or defer it; after that one choice, the usual policy resumes,
including the decision when to use any saved card. Do not alter
certified wins or choices when immediate Road Building changes the
Longest Road award. Require at least one new currently legal settlement
site opened by the incumbent's actual preview of its two free placements.
The preview finishes before later production or trade, using only the
public topology and the same actor's cards.

The base head sees current scores, best pip count and settlement
affordability. The topology head also knows whether rivals can already
occupy those routes or block the candidate settlement site by placing
next to it. Rival reach is public geometry rather than known rival
affordability. Compare the base ranking at exactly the same edit count
as the topology head, with separate fit/hold boards and identical dice
and deck tapes for the exact choices. A secondary observation is any new
structural point over the next three laps, counting paired observations
only. These branches are conditional continuations, not a prospective
full-game comparison.

```sh
python -m training train_road_card_reserve --output experiments/challengers/477/paired.json
python -m training audit_road_card_reserve --input experiments/challengers/477/paired.json --output experiments/challengers/477/audit.json
```

## Results

Census support out of 72 boards per style and fold: fitting boards 45/45
ordinary/strict; held boards 34/41. The held comparison had 12 menus
per market and eight paired tapes per menu.

| Market | Natural | Always switch | Base | Equal-edit base | Topology |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 46 | 38 | 46 | 46 | 46 |
| Strict | 40 | 41 | 40 | 40 | 40 |

Each count is out of 96 matched conditional tapes. The topology head made
zero ordinary edits and four strict edits; it differed from its equal-edit
control on two strict menus. Within the common short horizon, the topology
head observed 55 additional structural point events in 80 ordinary paired
tapes and 45 in 78 strict tapes, compared with natural's 55 and 48.
No decision lift, prospective validation, or release. Four exact menu
replays plus a checked refit; 1,553 tests run with one skip.
