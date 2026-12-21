# 478: Compare public two-action economic frontiers

When no city or settlement is payable immediately, compare the bot's
natural road, maritime exchange or end-turn choice with a legal choice
of a different kind. Search at most the top three incumbent-scored options
per alternate kind. For each first action enumerate an optional second
deterministic paid move from its exact public afterstate. End turn has no
second move. Protect certified wins, immediately decisive points and
immediate Longest Road award changes on the first move.

Value each reachable leaf for three goals: funding another city,
expansion toward a settlement, and keeping spendable or port-convertible
reserves. Nominate the alternate only when its separately best three
values sum to an improvement, with a bound on the incumbent-score
sacrifice. These separate values need not be achievable in a single
leaf. Record the best collective leaf and its shortfall from the
separate optima. Those shortfalls and the goal-specific values are the
additional features for the frontier head over the base contender.
Both see aggregate gain and menu breadth.

Sample exact natural and alternate first actions on shared continuation
tapes. The second move is a feature, not a commitment: the real policy
chooses all subsequent moves normally. Fit only on fitting boards and
compare the frontier head with the base scores at the frontier head's
edit budget on fresh held boards. Conditional branch wins and later
structural points are diagnostics, not prospective full-game win rates.

```sh
python -m training train_two_action_leaf_frontier --output experiments/challengers/478/paired.json
python -m training audit_two_action_leaf_frontier --input experiments/challengers/478/paired.json --output experiments/challengers/478/audit.json
```

## Coverage result

The 60-board fitting census scanned 480 natural trajectories across
both markets, four focal seats and six opposing orders. It found
alternates in 16 ordinary trajectories on 15 boards, and nine strict
trajectories on eight boards. Fourteen qualifying distinct boards per
market were required before fitting. The nominated follow-up was most
often another road: 13 of 16 ordinary and five of nine strict menus;
only three ordinary and two strict nominees ended in a city or settlement.
No labels or ranker fit, no held evaluation and no release. The audit
replayed two exact positive and two exact negative sources. This result
is about coverage under the specified proposal, not its win rate.
