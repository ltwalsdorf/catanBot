# Challenger 323: re-evaluate the objective instead of forcing a second move

The previous two-move construction plan committed to a second action regardless of what the incumbent would choose after the first. This experiment instead tests an adaptable second decision. It proposes a legal economic action from either a productive expansion objective (points, added production, new settlement access and ports) or a city/development funding objective (points, retained inventory and funded recipes). These fixed objectives generate alternatives; paired terminal wins fit whether the selector should follow an objective. Paying for a development card does not look at the draw.

Source choices come from the first unlocked eligible main-phase decision of an incumbent turn, with 3–7 focal points and no visible opponent closeout. The proposal must change the concrete action family. Trade prompts and guaranteed-win queues remain untouched. On the same paired future, compare (1) literal incumbent, (2) the same first replacement followed by incumbent, and (3) the replacement plus one reevaluation under the same objective at the next eligible economic decision of the next focal turn. No second action is promised in advance. Further decisions revert to incumbent.

Both models are frozen from fit terminal outcomes before opening the time-matched, board-disjoint holdout. The conservative selector requires predicted improvement over both the unchanged and one-shot controls. Natural full games are played after the two decision windows, but this is a conditional intervention diagnostic, not head-to-head validation of a policy that switches throughout a game.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_adaptive_objective_rank --output experiments/challengers/323/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_adaptive_objective_rank experiments/challengers/323/paired.json experiments/challengers/323/audit.json
```

## Held results

The outcome-free census covered 576 source games, with 36 distinct boards per fold, all seats and all opponent orders. The fit used 64 menus; the held test used 48. The audit verified 1,344 completed terminal branches and checked that the adaptive and one-shot outcomes agree when the adaptive branch makes no second change.

| Opponents | Incumbent | One shot | Adaptive | Learned selector |
|---|---:|---:|---:|---:|
| Ordinary | 44/96 | 43/96 | 40/96 | 45/96 |
| Conservative traders | 37/96 | 35/96 | 35/96 | 36/96 |

The adaptive arm actually took a second alternative on 47 of 96 ordinary tapes and 51 of 96 conservative tapes; that extra choice did not improve the one-shot outcomes in either panel. The selector intervened at three ordinary and three conservative menus, short of the edit and consistency gates. The full suite ran 1,151 tests with one skip. No prospective screen and no release.
