# Challenger 279: wait or make the equal-count trade

A 1-for-1 (or other equal-count) trade doesn't increase hand size directly, but it can change whether production before the buyer's next turn leaves a build affordable. The model uses public production and compares the value of the current hand against the offered hand at the next spending window. It never blocks a trade that immediately enables a point build, or changes a counteroffer or a winning proof.

| Profile | Ordinary fit wins / 216 | Strict fit wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 90 | 39 |
| Immediate recipe control | 90 | 39 |
| Payout forecast | 91 | 39 |
| Payout forecast with best recipe kept on a seven | 91 | 39 |

All 1,344 fit games completed. Neither variant reached the preset margins, so there was no holdout screen or promotion. In the independent audit, the diagnostic payout forecast made three direct reversals in 96 strict games and none in 96 ordinary games. Wins and paid point builds were unchanged versus both controls. The forecast freezes bank and board between rolls and stops after the first seven. The audit does not qualify a release.

From the repo root: `python -m training train_equal_trade_wait --workers 7 --output experiments/challengers/279/challenger-279-equal-trade-wait.json`
