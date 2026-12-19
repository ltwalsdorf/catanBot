# Challenger 408: same-price targeting from public quote history

The incumbent chooses the outgoing cards, requested cards, and opportunity. The experiment can replace only the recipient, once per game at the first eligible unprotected 1-for-1 offer. A rival’s own public offer or counteroffer in the preceding 16 turns supplies a recency signal when its requested resource is the card we are offering and its offered resource is the card we are requesting. A multi-resource offer contributes pairwise signals, not evidence that the rival will accept any individual pair on its own. Completed trades, passive accepts, and private events contribute nothing to this history. Both alternatives require a minimum incumbent-model estimate of affordability and avoid targeting a much higher scoring rival.

- **Anchor:** exact live Robust Evolution 70.
- **Static:** choose the payable alternative with the highest estimated affordability, ignoring the history when ranking alternatives. It shares the history-based *eligibility* gate.
- **Signal:** prefer the alternate with the most recent matching quote; it must outrank the anchor on that signal.
- **Router:** fit a ridge head on paired full-game win differences to choose among the three arms. Compare with a constant fit-only choice and frequency-preserving shuffles within seat, order, and trading regime.

Both regimes contain the current incumbent, Graph Imitation, and Frozen Planning. The conservative wrappers reject giving away net cards. All four focal seats and balanced rival orders are paired with identical initial seeds and dice streams. Replacing a recipient never raises the price, claims access to the rival’s actual cards, or overrides a locked sequence or an available immediate city or settlement. An exact deal is credited only if the intended parties and bundles are confirmed before any counter, rejection, or cancellation. Trace hashes distinguish actual replanning from deterministic no-op rows.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_public_quote_recipient \
  --output experiments/challengers/408/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_public_quote_recipient \
  --input experiments/challengers/408/paired.json --output experiments/challengers/408/audit.json
```

Fit: 36 boards, 144 paired matches per lineup. Held: 72 fresh boards, 288 paired matches per lineup. These are exploratory tests, not a release panel. The preflight requires at least 20 fit opportunities in each regime. The router must then exceed all comparison arms by 1.5 percentage points in both lineups with sufficient changed decisions before progressing to independent validation.

## Result

| Held lineup | Anchor | Static | Signal | Router |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 114 / 288 | 111 / 288 | 111 / 288 | 112 / 288 |
| Conservative | 113 / 288 | 116 / 288 | 116 / 288 | 117 / 288 |

The fixed comparison changed the offer in 86 ordinary and 85 conservative games. The learned choice changed 38 and 39, respectively. The fixed signal did not beat the static choice in either market. On conservative held games, the router won four more than the incumbent but only one more than either fixed alternative and tied the 95th-percentile shuffled comparator (117). The router’s watched exact deals were 13 ordinary and 9 conservative, compared with 14 and 15 for the incumbent. No independent validation or release. Robust Evolution 70 remains the published model.

History chose a genuinely different alternate from the static arm in just 15 ordinary and 13 conservative held games (four and two contrasting win outcomes, respectively). The apparent gains against the anchor cannot be attributed to the history signal. This is an exposure measurement, not a conditional estimate of its effect.
