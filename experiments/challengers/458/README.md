# Challenger 458: Does the most recent bank trade help rank the next move?

The previous two-action experiment often proposed the build the incumbent would have picked after the exchange anyway. This diagnostic instead acts **after a bank or port trade the incumbent actually made**. Every labeled menu contains two different legal choices. One is a road or development purchase which requires the exact newly received resource because the previous hand was short of it. The other does not depend on that receipt. A move which uses the same resource but could already afford that part of its cost is in the second class, so this is a dependency distinction, not a claim that a specific card stays in hand. Preserve the literal incumbent decision and nominate its best scored action in the opposite class.

Require the same seat and turn and an exactly reconstructed hand from the immediately preceding exchange. Exclude funded point builds, moves that change the focal bot's current point total relative to the incumbent choice, threats at nine points, and certified winning plans. Only the acting player's own hand, public state and legal actions are read when generating or ranking candidates.

The two terminal counterfactuals use matching random futures. A compact linear ranker with no exchange history is compared to one with extra context from the actual exchange: rate, resources paid/received, bank supply and their interactions with direction and standing. An equal-edit-budget control separates the value of different decision selection from the mere number of edits. The menu selection never uses outcomes, and the rankers are trained only on fit boards.

Ordinary and strict traders each use exact Robust Evolution 70, Graph Imitation and Frozen Planning opponents. Each fold schedules 84 boards, all four focal seats and six rotating opponent orders, with disjoint fit/hold bands. These are conditional outcomes from selected decision states, not full-game policy win rates.

```sh
python -m training train_post_exchange_receipt_rank --output experiments/challengers/458/paired.json
python -m training audit_post_exchange_receipt_rank --input experiments/challengers/458/paired.json --output experiments/challengers/458/paired.audit.json
```

## Results

- Fit census unique boards with menus (ordinary early/later, strict early/later): 75, 75, 78, 75.
- Fit, ordinary: 16 menus, 96 matched tapes. Natural / alternate / base / equal-edit base / receipt-context wins: 35 / 34 / 35 / 38 / 39. Receipt-context edited 4 menus and disagreed with its equal-edit control on 2 menus.
- Fit, strict: 16 menus, 96 matched tapes. Natural / alternate / base / equal-edit base / receipt-context wins: 42 / 36 / 42 / 42 / 45. Receipt-context edited 2 menus and disagreed with its equal-edit control on 4 menus.
- Hold census unique boards with menus (ordinary early/later, strict early/later): 82, 73, 82, 75.
- Hold, ordinary: 12 menus, 96 matched tapes. Natural / alternate / base / equal-edit base / receipt-context wins: 33 / 36 / 33 / 32 / 30. Receipt-context edited 4 menus and disagreed with its equal-edit control on 6 menus.
- Hold, strict: 12 menus, 96 matched tapes. Natural / alternate / base / equal-edit base / receipt-context wins: 18 / 14 / 19 / 18 / 15. Receipt-context edited 5 menus and disagreed with its equal-edit control on 6 menus.

Decision: No advancement from diagnostic. The live model and website are unchanged.
