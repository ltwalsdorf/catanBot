# Ch496: Rank second settlement-and-road packages

At the incumbent's actual second setup settlement, nominate a package using Graph Imitation for both the second settlement and its legal setup road. The natural package uses the incumbent for both. Only menus with distinct settlement nominations qualify. Every other move remains with its original policy, so after the second road the incumbent resumes play immediately. This samples broad, executable alternatives rather than modifying the narrow Ch495 gate.

Fit and held folds each use 72 fresh boards, starting at 51547000 and 51549000, with four seats and a rotation of all six rival orders. Selected fitting and held menus use 14 and 12 distinct boards per market, respectively. At each selected menu, both packages are played through the end of setup. We record legal one-paid-road sites immediately after the package and again after all setup opponents have placed. The fitted route head only sees the immediate, publicly computable projection. It does not see later placements, the hidden trading regime, or actual terminal outcomes as inputs. The comparison head uses only public production, incumbent score contrast, and seat. An additional comparator matches the route head's edit count.

After setup, paired terminal continuations use common dice, theft and development-card tapes. They are conditional decision labels, not full-policy win rates. A candidate would need a separate untouched comparison over at least 1,008 games per policy in each lineup. No production files are modified.

```sh
python -m training train_second_package_route_rank --output experiments/challengers/496/paired.json
python -m training train_second_package_route_rank --output experiments/challengers/496/paired.json --audit
```

## Result

28 fitting and 24 held menus yielded 360 paired terminal tapes and 720 terminal continuations. Held ordinary natural/always Graph/basic/equal-edit/route totals were 35/39/32/35/32 of 96. Held conservative totals were 28/21/27/25/25 of 96. The route head made four edits per market and differed from the equal-edit control on two menus. The held incumbent packages had 27 immediate sites, 19 still open after setup, versus 25 and 18 for Graph packages in each market. No prospective panel or release.
