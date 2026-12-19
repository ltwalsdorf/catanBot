# Challenger 378: when a paid road converts into port savings

Matched the incumbent's paid road to another paid road that unlocks a different
settlement of comparable production yield (within two pips). Exactly one target
would improve the bank rate. The hand was no more than two cards short of paying
for settlement after either road. The existing policy made all later choices;
the target settlement was not forced. Ports are scored as used only when a real
bank trade would have cost more without the target building, holding all other
buildings fixed. The board's alternate ports can make this saving zero.

Fresh 72 boards per fold, four focal seats, six opponent orders and ordinary
and conservative traders, 1,152 source trajectories and 100 available
route menus. 39 fitting and 36 held board-menus passed the coverage floor.
The geometry and maritime ridge rankers froze before held outcomes. Actual
target settlement recorded through turn +16; attributable rate savings
through +40; wins at terminal. 594 continuations with paired chance.

| Held direction | Menus | Original wins | Alternate wins | Original cards saved | Alternate cards saved |
|---|---:|---:|---:|---:|---:|
| Ordinary, away from port | 7 | 22 | 19 | 76 | 0 |
| Ordinary, toward port | 11 | 29 | 26 | 0 | 36 |
| Conservative, away from port | 10 | 22 | 28 | 107 | 0 |
| Conservative, toward port | 8 | 11 | 15 | 0 | 45 |

Actual bank savings did not translate into a consistent win-rate gain.
Neither ranker edited any held move. No prospective screen or release.

`python -m training train_paid_road_port_conversion --output experiments/challengers/378/paired.json`  
`python -m training audit_paid_road_port_conversion experiments/challengers/378/paired.json`
