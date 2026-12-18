# Challenger 362: Use public threats in late-game move ranking

**Archived.** A rival at nine was a useful test condition, but the added public threat features did not improve win counts across both trading regimes. No native validation or release.

From 1,344 exact source games, the census identified 64 fit and 48 held post-roll menus with the focal player at 6–9 points and the strongest rival publicly at 7–9. Selection balanced ordinary and strict trades and whether a rival was publicly at nine. Both moves were legal; winning certificates and deterministic immediate wins were excluded. The basic features described the legal move's effects on the focal player; the richer head also saw public rival score, seat order, card counts, production and award proximity. Neither accessed opponents' hidden card types. Four fit and eight held matched futures gave 1,280 terminal continuations.

| Held group | Incumbent | Always alternate | Basic | Threat-aware |
|---|---:|---:|---:|---:|
| Ordinary, all | 60/192 | 59/192 | 59/192 | 59/192 |
| Strict, all | 48/192 | 44/192 | 41/192 | 42/192 |
| Ordinary, rival at nine | 22/96 | 21/96 | 25/96 | 24/96 |
| Strict, rival at nine | 19/96 | 22/96 | 17/96 | 19/96 |

The richer head made 10 ordinary and 15 strict overrides, but the gain in the ordinary rival-at-nine group did not repeat in strict games. Only four held menus had the focal player at nine once certified wins were removed, so this is not strong evidence about that narrower case. The held opposite-half selection diagnostic was zero wins overall versus +21 when selecting and scoring on the same halves. The audit rebuilt the plan and frozen models and reproduced held results. The suite ran 1,264 tests with one skip.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_late_public_threat_rank --output experiments/challengers/362/paired.json
python -m training audit_late_public_threat_rank experiments/challengers/362/paired.json experiments/challengers/362/audit.json
```
