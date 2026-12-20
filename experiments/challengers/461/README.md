# Challenger 461: Compare who benefits from an incoming trade

A trade can accelerate the opponent even when it helps the bot. This diagnostic compares training on terminal wins alone, terminal wins plus the responder’s own visible point change, and terminal wins plus the responder’s visible point change net of the quote maker’s progress. The two additional targets have the same fixed weight and clipping. The response rankers receive identical current information: the acting seat’s legal options and hand, public board and scoring, and the actual quote. They cannot see the opponent’s hand, private victory points, or the branch outcomes as features.

Use actual off-turn quotes from the active player. Keep the incumbent’s exact response. If it would accept, the alternative is to reject; if it would reject or counter, the alternative is to accept the original quote. Reproduce the negotiation in the real simulator. The matched simulations track closure, public points gained by the maker on the offer turn, and both original participants’ public scores at the end of the responder’s next own turn (or at the actual terminal state if earlier). No other rival is substituted mid-branch. Finish every simulation for the win label and report incomplete short-horizon observations separately.

Fit and held sets use disjoint 66-board bands with four focal seats and all six opponent orders. Opponents are Robust Evolution 70, Graph Imitation and Frozen Planning in ordinary and strict trading lineups. Select balanced legal menus with the quote maker leading among opponents or not, without inspecting outcomes. Compare the race target with the two other heads at the same edit budget. These are selected-position conditional continuations, not prospective game win rates.

```sh
python -m training train_offer_public_race_rank --output experiments/challengers/461/paired.json
python -m training audit_offer_public_race_rank --input experiments/challengers/461/paired.json --output experiments/challengers/461/paired.audit.json
```

## Results

- Fit, ordinary: 66/66 covered boards with leading/nonleading quote makers.
  Natural / alternate / win-only / own-points / matched win / matched own / relative-race wins: 30 / 28 / 33 / 33 / 33 / 33 / 33 out of 96 matched tapes.
  Maker points differed in 3 menus during the offer turn and 3 by the responder’s checkpoint. Race made 4 edits and differed from its matched win/own controls on 0/0 menus.
  Early terminal censoring in 0 natural and 0 alternate continuations. Actual bilateral trade closed on 36 and 72 tapes, respectively.
- Fit, strict: 66/66 covered boards with leading/nonleading quote makers.
  Natural / alternate / win-only / own-points / matched win / matched own / relative-race wins: 35 / 41 / 42 / 42 / 42 / 42 / 42 out of 96 matched tapes.
  Maker points differed in 2 menus during the offer turn and 2 by the responder’s checkpoint. Race made 5 edits and differed from its matched win/own controls on 0/0 menus.
  Early terminal censoring in 0 natural and 0 alternate continuations. Actual bilateral trade closed on 30 and 66 tapes, respectively.
- Hold, ordinary: 66/66 covered boards with leading/nonleading quote makers.
  Natural / alternate / win-only / own-points / matched win / matched own / relative-race wins: 36 / 27 / 32 / 32 / 32 / 32 / 32 out of 96 matched tapes.
  Maker points differed in 2 menus during the offer turn and 2 by the responder’s checkpoint. Race made 3 edits and differed from its matched win/own controls on 2/2 menus.
  Early terminal censoring in 0 natural and 0 alternate continuations. Actual bilateral trade closed on 32 and 64 tapes, respectively.
- Hold, strict: 66/66 covered boards with leading/nonleading quote makers.
  Natural / alternate / win-only / own-points / matched win / matched own / relative-race wins: 31 / 38 / 32 / 32 / 32 / 32 / 32 out of 96 matched tapes.
  Maker points differed in 3 menus during the offer turn and 3 by the responder’s checkpoint. Race made 1 edit and differed from its matched win/own controls on 0/0 menus.
  Early terminal censoring in 0 natural and 1 alternate continuation. Actual bilateral trade closed on 32 and 64 tapes, respectively.

Decision: No advancement from diagnostic. Current site unchanged.
