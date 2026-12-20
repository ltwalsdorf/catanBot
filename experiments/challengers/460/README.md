# Challenger 460: Witness two scoring options on a future turn

Train a midgame legal-action ranker to leave the bot a second way to score, rather than predict from static affordability alone. At protected 4–7 VP positions preserve the incumbent’s action and nominate one different economic action with equal immediate projected points. Compare their matched terminal continuations against exact Robust Evolution 70, Graph Imitation and Frozen Planning in ordinary and strict trading lineups. There are no model changes during these continuations beyond the initial action.

On the first ordinary main-phase view in each of the next three own turns, count legal, immediately scoring options in distinct families: upgrade to a city, build a settlement, place a road that takes Longest Road, or play a Knight that takes Largest Army. Two options must be available **in the same view**; this is not a union across turns or evidence that both costs can be paid together. Random VP draws, pre-roll views, speculative trades and plans requiring multiple further actions are not options. A branch ending before a visit has no observation for that visit; the report tracks branches with no observations.

The baseline target is the matched win difference. The other two models add a fixed 0.25 times the observed difference in access to any option or to at least two simultaneous options. The feature set is identical across heads and describes only the present legal view; future observations are training labels, never inputs. The controls match the number of edits to isolate better selection from more chances to edit.

Fit and held bands are board-disjoint, each 60 boards with four seats and six balanced opponent orders. Terminal outcomes from these selected positions are not whole-game win rates.

```sh
python -m training train_future_scoring_flex_rank --output experiments/challengers/460/paired.json
python -m training audit_future_scoring_flex_rank --input experiments/challengers/460/paired.json --output experiments/challengers/460/paired.audit.json
```

## Results

- Fit, ordinary: 60/60 covered boards at 4–5/6–7 VP.
  Natural / alternate / win only / any option / matched win / matched any / two-option wins: 37 / 33 / 41 / 41 / 41 / 41 / 41 out of 96 matched tapes.
  Single-option access differed on 8 menus; two-option access differed on 1 menu. The two-option head made 3 edits, differing from equal-edit win and any-option controls in 0 and 0 menus.
  No next-own main-phase observation on 10 natural and 10 forced-alternative branches.
- Fit, strict: 60/59 covered boards at 4–5/6–7 VP.
  Natural / alternate / win only / any option / matched win / matched any / two-option wins: 31 / 27 / 32 / 32 / 32 / 32 / 32 out of 96 matched tapes.
  Single-option access differed on 11 menus; two-option access differed on 2. The two-option head made 3 edits, differing from equal-edit win and any-option controls in 0 and 4 menus.
  No next-own main-phase observation on 2 natural and 2 forced-alternative branches.
- Hold, ordinary: 60/60 covered boards at 4–5/6–7 VP.
  Natural / alternate / win only / any option / matched win / matched any / two-option wins: 41 / 44 / 40 / 40 / 40 / 40 / 40 out of 96 matched tapes.
  Single-option access differed on 9 menus; two-option access differed on 0. The two-option head made 2 edits, differing from equal-edit win and any-option controls in 0 and 0 menus.
  No next-own main-phase observation on 8 natural and 6 forced-alternative branches.
- Hold, strict: 60/60 covered boards at 4–5/6–7 VP.
  Natural / alternate / win only / any option / matched win / matched any / two-option wins: 30 / 30 / 31 / 31 / 30 / 31 / 31 out of 96 matched tapes.
  Single-option access differed on 8 menus; two-option access differed on 2. The two-option head made 1 edit, differing from equal-edit win and any-option controls in 2 and 0 menus.
  No next-own main-phase observation on 0 natural and 0 forced-alternative branches.

Decision: No advancement from diagnostic. Current published bot unchanged.
