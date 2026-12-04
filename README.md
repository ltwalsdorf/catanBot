# catanBot

See [MISSION.md](MISSION.md) for the project milestones.

## Four-player simulator

Run from the repository root with Python 3.12. The simulator uses the standard library.

```powershell
python -m unittest -v
python run.py --seed 42 --record game.json
python run.py --replay game.json
python run.py --games 100
python run.py --balanced --games 100
```

The runner uses four scripted bots and checks resource conservation, settlement distance, and piece limits after every action. Batch runs report wins by seat, completed player trades, and any seeds that reach the action limit. Recording a game saves its seed, dice mode, actions, and winner so that the same game can be replayed.

`Game.step(Action(...))` validates and applies a move. `Game.view()` returns the acting player's observation and available actions. Trade offers, counters, and discards use parameterized actions, with validation of the submitted resource quantities. To inspect another player's visible events, use `Game.view(seat=...)`. Tests can supply a board, dice totals, and development draws to exercise specific situations.

The simulator uses the [Colonist four-player base rules](https://colonist.io/catan-rules/) and published [bank-shortage behavior](https://blog.colonist.io/updated-timers/) as references. The default uses independent dice. Balanced mode models the published [dice deck and repeat weighting](https://blog.colonist.io/balanced-dice-designing/). Bank counts are visible, and discard types are public by default, as in the [Colonist log consumed by Explorer](https://github.com/glasperfan/explorer/blob/master/explorer.js#L328-L355). Tests can set `public_discards=False` to model hidden discards.

The rules tests use constructed scenarios. Live Colonist replay parity has not been verified. Board and port layouts use the simulator's seeded generator, and broadcast trade responses are processed in seat order. Exact Colonist map generation, trade response ordering, and balanced dice sampling remain unverified.

## Opponent resource tracker

Create a `ResourceTracker(seat)` for each player before setup. After each action, pass `game.view(offset, seat=seat)` to `tracker.update()`, where `offset` is the event count before that action. Query `hand_probabilities`, `expected_counts`, or `afford_probability` for a seat. The tracker uses the observer's own hand, visible events, hand sizes, and bank counts.

Hidden robber steals are weighted by the victim's card counts. Hidden discards use a uniform prior over feasible discard bundles before conditioning on visible evidence. The tracker enumerates distinct joint hands, so its cost grows with the number of plausible hands.

## Weighted baseline tournament

Run `python tournament.py` to tune the weighted bot and evaluate it against three fixed opponents. Each seed is played once per candidate seat. The default uses 24 seeds for tuning and 40 disjoint seeds for evaluation. The evaluation compares the original weights, the selected weights, and the selected weights with opponent-hand estimates disabled.

The policy scores legal moves using production, resource diversity, expansion opportunities, development cards, and trade value. It considers one-for-one offers of surplus resources, weighs the chance an opponent can fulfill the offer, and discounts trades that help a player who is close to winning.

The initial weight-only search selected `TUNED_WEIGHTS`. The selected configuration won 50 of 96 tuning games. On evaluation seeds 20000 through 20039, the tuned bot won 67/160 games (41.9%), the original won 65/160 (40.6%), and the tuned bot without hand estimates won 64/160 (40.0%). These margins are small and describe this evaluation panel.

A second held-out evaluation on seeds 30000 through 30079 reversed the tuning result. The original won 134/320 (41.9%), the tuned bot won 131/320 (40.9%), and the tuned bot without hand estimates won 123/320 (38.4%). Across both evaluations, the original won 199/480 games and the tuned bot won 198/480. The tuned configuration is a candidate benchmark. A win-rate improvement over the original remains unverified.

### Direct comparison

Run `python tournament.py --planning --tuning-seeds 8 --evaluation-seeds 24` to tune the road and trade planning policy against the original weighted bot. Each board seed is played with two copies of each policy and all six possible assignments of those policies to seats. A 50% win share is the equal-performance reference. The hand-estimate comparison uses the same selected weights on both sides and enables the tracker for only one side.

Road planning looks up to three additional roads past the proposed edge, discounts distant settlement sites, and excludes routes through occupied intersections. Trade planning values the change in resources needed for a specific build and checks whether the board has a legal settlement site or an upgradable settlement.

On the 24 held-out board seeds, the planning policy beat the original weighted policy 83 to 61 across 144 games. In the same-policy comparison, the tracker-enabled and tracker-disabled sides split the wins 72 to 72. Use `WeightedBot(seed, seat, PLANNING_WEIGHTS)` from `weighted_bot.py` to instantiate the selected planning policy.
