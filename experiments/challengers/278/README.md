# Challenger 278: keep a first-road fallback

The first setup road still favors a port, but this experiment values fallback inland settlement sites when later picks might block the coastal branch. Three public snake-draft scenarios estimate what remains reachable. The mean version values the average scenario; the floor version also emphasizes the worst. The matched comparison uses the original soft coastal preference without those scenarios. Paid actions and initial settlement selection are unchanged.

| Profile | Ordinary fit wins / 216 | Strict fit wins / 120 |
| --- | ---: | ---: |
| Robust Evolution 70 | 84 | 32 |
| Matched coastal preference | 90 | 35 |
| Mean | 91 | 35 |
| Floor | 89 | 34 |

All 1,344 fit games completed. The mean gained one win over the matched control (+0.46 percentage points), short of the preset +0.50 point margin. Neither model advanced to holdout screening.

The independent audit confirms the mechanism but not a competitive improvement: viable first branches after setup increased from 63 to 76 of 96 ordinary games and from 65 to 79 of 96 strict games versus the matched control. Wins fell from 38 to 36 ordinary and were unchanged at 32 strict. The save is diagnostic only; nothing was deployed.

Reproduce from the repository root with `python -m training train_port_branch --workers 7 --output experiments/challengers/278/challenger-278-port-branch.json`.
