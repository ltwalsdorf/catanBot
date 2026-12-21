# Ch506: Spend or reserve a development-card receipt

On the first natural main decision immediately after the acting bot receives
resources from Year of Plenty, Monopoly, or a post-roll Knight theft, record
its own hand before and after the observed receipt. Use only its own visible
resources and public board information. Compare the natural move with the
best-scored literal legal move in the opposite payment-dependency category:
an action depends on the receipt when the pre-receipt hand alone could not
pay the outgoing resources. This is a counterfactual funding distinction,
not tracking physical card identity. It does not include bank receipts;
bank exchanges can be follow-up actions and their actual outgoing port rate
is used. Preserve certified wins, and do not move across intervening
decisions or turns.

Use the same paired terminal tapes for a plain ranker, a receipt-context
ranker, and a ranker also seeing the legal city/settlement purchases and
hand or score changes left immediately after each move. Match edit counts
when comparing rankers. This differs from Ch458's post-bank context by
studying actual development-card receipts and allowing follow-up city and
settlement alternatives below the finish guard.

72 boards per partition (52547000 and 52549000), all seats, all six exact
incumbent / Graph Imitation / Frozen Planning rival orders, both ordinary
and conservative trading. Distinct-board sampling per market, 16 fitting
and 12 held menus, six fit and eight held tapes per menu. These are
conditional continuations with one action changed, not prospective wins.

```sh
python -m training train_post_dev_receipt_rank --output experiments/challengers/506/paired.json
python -m training train_post_dev_receipt_rank --output experiments/challengers/506/paired.json --audit
```

## Results

First eligible follow-up menus occurred in 116/288 ordinary and 131/288
conservative fit sources, and 112/288 and 125/288 held sources. Held support
covered 60 and 64 boards. Held selections included 16 Year of Plenty and
eight Monopoly receipts, no Knight receipts. The 32 fit and 24 held menus
produced 384 matched tapes and 768 terminal continuations.

| Held market (96 tapes) | Natural | Alternate | Plain | Receipt | Equal-edit plain | Equal-edit receipt | Project |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 49 | 46 | 48 | 46 | 48 | 46 | 46 |
| Conservative | 34 | 26 | 31 | 29 | 31 | 29 | 28 |

The project head matched the receipt head's ordinary edits and made two
different conservative choices without recovering more wins. This does not
measure Knight follow-ups separately. No prospective test or release.
