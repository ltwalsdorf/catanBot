# Challenger 390: city placement under natural robber response

At the incumbent's first qualifying city choice per game, compare another city at the same cost and within seven policy score units. Require a distinct tile-exposure pattern; preserve near-win choices and locked sequences. The static head sees the earlier single-outage production forecast; the terminal head adds three opponent-overlap summaries and the current robber; the auxiliary head additionally fits and modestly rewards lower realized site exposure. Exposure counts roll opportunities in the eight global turns after placement with the robber parked on a hex touching the new city. It measures blocked opportunities, not resources that would certainly have paid. Both branches use equal future chance seeds; opponent reactions proceed naturally.

Seed 40947000; 72 fitting and 72 untouched boards, four seats, six opponent orders and ordinary/conservative regimes, totaling 1,152 source trajectories. Menus covered 218/211 fitting and 205/210 held; labeled 28/28 and 24/24 respectively. 1,328 terminal continuations passed the paired-data audit.

Held focal wins, anchor / always alternate / static / terminal / auxiliary: 76 / 71 / 76 / 76 / 76 of 192 ordinary, 80 / 72 / 84 / 84 / 84 of 192 conservative. The auxiliary and terminal heads chose identically in all held menus. Always switching reduced exposure from 506 to 404 opportunities in ordinary games but increased it from 430 to 547 in conservative games; it lost more often in both. Fewer blocked opportunities alone were not a sufficient criterion. No full-game screen or release.

`OPENBLAS_NUM_THREADS=1 python -m training train_city_robber_response --output experiments/challengers/390/paired.json`  
`OPENBLAS_NUM_THREADS=1 python -m training audit_city_robber_response experiments/challengers/390/paired.json`
