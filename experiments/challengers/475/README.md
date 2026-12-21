# 475: Read the negotiation path before accepting or countering

Test whether the visible events from the current offer maker's turn help
rank a literal trade response. The natural response is kept exactly. An
accept can be changed to reject, or a natural reject or counter can be
changed to accepting the original offer. The alternative is always
available in the actual, unmodified decision menu. Don't bypass winning
certificates or intervene when anyone is already at nine visible points.

The base head sees current offer terms, public points, hand counts and the
focal bot's available resources and build options. An extended head sees
earlier public offers with the same requested bundle, whether the same
price has been tried, the best amount previously offered for those terms,
and how often seats declined before the offer reached this menu. The
history resets at the maker's roll. A broadcast retarget does not count
as a second independent price quote. The learner uses actor-filtered
events; it does not learn a rival's private resources from the simulator.
Select only menus with observable prior negotiation context.

Fit on paired terminal outcomes under identical sampled dice and deck
tapes, then freeze the rankers before fresh held continuation labels.
Use the same edit count for the base ranking control as the extended
head. A secondary signal records whether the negotiation still reaches
an exchange between these two players before that offer chain ends,
not necessarily at the original price. These are conditional rollouts,
not prospective full-game wins.

```sh
python -m training train_trade_negotiation_path --output experiments/challengers/475/paired.json
python -m training audit_trade_negotiation_path --input experiments/challengers/475/paired.json --output experiments/challengers/475/audit.json
```

## Coverage result

Across 72 fitting boards, all four focal seats and two trading modes
(576 natural trajectories), the ordinary/strict funnel counted 3,898/4,552
incoming menus under the win guard, 2,273/2,725 on the maker's turn in the
point range, and 2,180/2,568 with both literal choices. None of those latter
menus exposed an earlier negotiation step under the same-turn feature
definition. The minimum of 16 distinct boards per market was not met.
No model fit, held labels, prospective comparison, or release. The audit
replayed one natural source census per market. This does not rule out
signal from previous turns, or from opponents that renegotiate more often.
