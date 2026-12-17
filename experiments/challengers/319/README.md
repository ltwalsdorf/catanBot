# Challenger 319: shared legal-move ranker from frozen menus

This is the terminal-label and fit stage of the [Ch318 public afterstate census](../318/README.md). It does not by itself qualify a new model for publication.

## Design

The beforehand schedule took the first eight fitting and six holdout menus in each frozen family × score band × trading regime cell. The board groups are disjoint. The 128 fitting and 96 holdout menus retain every frozen action, with four of the preassigned futures per exact action. Each future is matched between the literal incumbent choice and all alternatives. Each continuation then returns to incumbent play and must finish with a winner, providing a comparison of one intervention only.

Both models fit the alternate minus incumbent terminal-win fraction from the same four futures per menu. A compact control receives action identities and the incumbent score difference. The richer model additionally receives public afterstate differences and eight prospectively chosen context × move interactions, including score × immediate points and hand size × cards retained. Both use ridge regression with equal total weight per menu rather than per action. The frozen intervention selects the highest predicted positive improvement only if it reaches 3.5 percentage points; otherwise the incumbent move stays. No opponent regime flag, future chance outcome, or hidden opponent card is a model feature. Fit weights were serialized before the first held rollout was submitted.

Held metrics compare unchanged incumbent, compact control, and the context ranker on both two-future halves under ordinary and conservative trading. The diagnostic requires both halves to improve in both regimes, at least eight edits per regime, no losses to the compact control in either half, and a positive lower board-bootstrap bound in each regime. This is stricter than following hindsight's best move and still not a prospective full-game validation. The census contained point builds as incumbent anchors only, so this experiment cannot test adding a point build the incumbent passed over.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_shared_afterstate_rank --output experiments/challengers/319/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_shared_afterstate_rank experiments/challengers/319/paired.json experiments/challengers/319/audit.json
```

## Held-out results and disposition

| Trading regime | Incumbent | Compact control | Shared context ranker |
|---|---:|---:|---:|
| Ordinary | 70/192 | 72/192 | 71/192 |
| Conservative | 64/192 | 59/192 | 61/192 |

The context ranker changed 16 ordinary and 22 conservative decisions. It fell short even before prospective full-game validation. In the separate contrast-level check using two future tapes per half, only 13/105 ordinary and 17/111 conservative paired action comparisons had nonzero terminal-win differences in both halves. Of those, 6/13 and 9/17 reversed direction, respectively. This diagnoses low repeatability at this budget; it does not establish that any particular action family is better or worse across normal games.

The audit reproduced the exact 224-menu selection, 2,948 terminal continuations, fit-only weights and frozen policy results. The full suite ran 1,139 tests with one skip. No publication and no changes to View, Play, or the incumbent.
