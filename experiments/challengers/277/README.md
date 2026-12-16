# Challenger 277: specialized port supply

This experiment asks whether the first paid step toward a 2:1 port is worth setting up at all: if the return settlement is unlikely to produce the card the port needs, favoring that coastal route might buy access without usable trades. All variants keep the initial settlement and paid-road decisions under their existing policies. None reads hidden opponent resources.

- **Matched:** existing soft port-quality opening preference, no extra resource forecast.
- **Forecast:** from each first-road direction, estimate the fit to the most promising return site under three public draft styles.
- **Joint:** consider up to four of those return sites, then allow a modest return-settlement rerank if the chosen first road leads to a compatible port.

The score counts expected pairs of the outgoing resource in eight normal rolls after reserving one card, requires a productive return site and some road material, and discounts a two-road port. It does not simulate payment decisions, bank scarcity, robber placement, or rival roads. All ordinary play remains the incumbent.

| Model | Ordinary fit wins / 216 | Strict-trader fit wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 87 | 45 |
| Matched coastal opening | 89 | 42 |
| Forecast | 88 | 43 |
| Joint road and return site | 83 | 43 |

All 1,344 games completed. Neither experimental variant beat both the live champion and the matched coastal control by the prespecified fit margins. No champion screen or promotion. The model file is a diagnostic configuration, not a public release. The independent audit is for behavior analysis, not promotion.

Run from the repository root:

```sh
python -m training train_port_economy --workers 7 \
  --output experiments/challengers/277/challenger-277-port-economy.json
```

The report records the frozen champion, seed bands, profile scores, and SHA-256 of the compressed board-level results.
