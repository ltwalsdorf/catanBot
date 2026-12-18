# Challenger 334: buy a development card under finish pressure?

**Archived, not released.** Penalizing an opponent win before the next focal turn did not change a single held-out decision relative to fitting terminal wins alone. Both rankers won 49/128 versus 46/128 ordinary and 39/128 versus 43/128 conservative. They did not proceed to native full-game validation.

We sampled 576 actual champion trajectories on 36 fitting and 36 separate diagnostic boards, rotating the focal seat and six opponent orders under ordinary and conservative trading. At eligible decisions, the focal player could buy a development card and a rival had at least seven visible points. We compared that purchase with another exact legal move (bank trade, pass, direct point, or road), preserving winning certificates and the rest of the incumbent. The 80 fitting and 64 held menus each had four matched futures. A win by the focal player before the next turn, an opponent win before it, and reaching that turn without a winner were separate events.

Exploratory held results differ by alternative and trader regime. Under conservative trading, buying won two more paired futures than taking the road (2 buy-only versus 0 road-only, 8 positions on 7 boards) but three fewer than building a direct point (1 versus 4, 8 positions on 8 boards). In ordinary trading those comparisons reversed (1 versus 3 for road, 9 versus 3 for direct point, both 8 positions on 8 boards). These small groups are diagnostics, not model win rates. See the archived tables for all four alternatives, position and board counts, and the three early finish events.

The audit verifies 1,152 terminal branches on 576 distinct paired futures and exact reconstruction of both fit-only rankers.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_late_purchase_race --output experiments/challengers/334/paired.json
python -m training audit_late_purchase_race experiments/challengers/334/paired.json --output experiments/challengers/334/audit.json
```
