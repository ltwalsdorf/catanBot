# Challenger 386: shrink noisy move values toward no effect

Use independently sampled halves of matched chance tapes to estimate how much of a move margin repeats, without measuring signal by the raw squared value of the same noisy rollouts. The menus have three or four exact legal economic choices, with structural points and winning sequences protected. The fitted comparison uses all within-menu action pairs with equal menu weight per trading style.

Both trained heads have the same features and regularization. The second shrinks its targets toward zero using the product of the independent tape-half margins as the signal estimate, and a pooled within-pair tape variance as noise. Train both on the same 44 prior **fit-only** menus from Challenger 385 plus 44 newly labelled menus, pinned separately. Neither uses prior or new held data for fitting. The new 72-board fit and 72-board held blocks covered 1,152 natural trajectories or prefixes and produced 1,676 complete new continuations. The audit reproduced the fit and evaluation.

Training's estimated squared effect was .00126, versus per-tape difference variance .23898. Mean retained margin weight was .0310. In the held menus, the cross-products between four-tape halves were negative estimates in both regimes (-.00347 ordinary, -.01563 conservative); the sampled outcomes do not establish reproducible move-level advantages.

| Held regime | Raw model margin MSE | Shrunk MSE | Zero-effect MSE | Incumbent / raw / shrunk wins |
|---|---:|---:|---:|---:|
| Ordinary | .03842 | .03687 | .03689 | 52 / 52 / 52 of 144 |
| Conservative | .01536 | .01413 | .01418 | 47 / 46 / 47 of 144 |

Shrinkage made no held interventions. The small error differences from zero do not support a win-rate improvement. This falsifies the proposed selector on these menus, not the possibility of learning useful strategy from other data. No public release or prospective screen. 1,317 tests ran, one skipped.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_reliability_shrinkage --output experiments/challengers/386/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_reliability_shrinkage experiments/challengers/386/paired.json experiments/challengers/386/audit.json
```
