# Challenger 337: Premium counters only on rejected offers

Test whether to ask for two cards when the incumbent would otherwise reject. Leave all incumbent acceptances and counteroffers unchanged. For naturally received one-for-one offers, compare outright rejection with a one-for-one counter requesting a substitute resource and a two-for-one counter requesting the same substitute plus the original payment. The rival and the card we offer are fixed across counters. Eligibility and quote selection use public information, own cards and tracked affordability. Neither the census nor feature selection reads hidden rival cards.

Collect 864 complete incumbent trajectories on 54 fit and 54 disjoint hold boards, all seats and balanced opponent orders, in ordinary and conservative conditions. Select 64 fit and 48 held reject menus per regime, each from a different source game, preferring board coverage then balanced seat/order. Label all three branches on four identical sampled future dice/hidden-outcome keys per menu, producing 2,688 complete continuations. Fit two regularized pairwise heads before labeling the held set: terminal wins and terminal wins plus 0.06 per net card actually obtained. Use the terminal head restricted to neutral quotes as an additional control. Compute paired confidence bounds by board. This is a single intervention per continuation, not an estimate of sustained policy win rate.

| Arm | Ordinary wins | Conservative wins | Ordinary exact closures | Conservative exact closures |
| --- | ---: | ---: | ---: | ---: |
| Reject | 80 | 77 | 0 | 0 |
| Always one-for-one | 75 | 70 | 16 | 16 |
| Always two-for-one | 74 | 75 | 7 | 0 |
| Learned neutral-only | 80 | 77 | 0 | 0 |
| Learned terminal | 80 | 77 | 0 | 0 |
| Learned terminal + net cards | 80 | 77 | 0 | 0 |

Each win count is out of 192 continuations; closure counts are out of 48 menus per regime. Conservative opponents reject a net card loss by definition. The premium closed some ordinary deals, but it lost six ordinary continuations relative to rejection. Neither learned head chose a premium: both attempted the same single ordinary and three conservative neutral counters, with no exact closures and no win changes. No native-game screen or release.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_reject_only_premium_rank --output experiments/challengers/337/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_reject_only_premium_rank experiments/challengers/337/paired.json --output experiments/challengers/337/audit.json
```
