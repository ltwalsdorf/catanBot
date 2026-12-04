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
