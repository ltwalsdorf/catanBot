# Ch479: next-lap rival conversion as a training target

At a real late/mid-game economic decision, compare the incumbent's move with its highest-scoring legal move of a different kind. Preserve certified and immediate wins. Target all rivals tied for the public lead at the decision. A conversion is any of those rivals gaining a visible point above that lead or winning, by the start of the focal player's next turn. A game ending first is a competing event, not an imputed continuation. No rival hand contents or unplayed development cards enter the feature row; the terminal outcome and public conversion are simulator labels.

Both compact ridge heads use identical features, paired continuations, fit boards and penalty. One learns terminal binary win lift alone; the other subtracts 0.25 for a rival conversion. Compare with the natural move, fixed alternative, and a terminal-only list truncated to exactly the augmented head's edit budget in each held market. This tests a training target, not a hand-coded policy, altered opponent, or full-game win rate. Multiple tapes from one board are dependent, and the held result is not release evidence.

Run from the repository root:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_next_lap_rival_conversion --output experiments/challengers/479/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_next_lap_rival_conversion --input experiments/challengers/479/paired.json --output experiments/challengers/479/audit.json
```

On 60 fresh boards per fold, 28 fit and 24 held menus produced 832 terminal branches. Held terminal tallies (natural/fixed/terminal-only/equal-edit/augmented) were 30/28/28/28/28 ordinary and 18/17/18/17/17 conservative, each out of 96 action-conditioned tapes. The augmented head chose the same actions as the equal-edit control in both markets. The conversion label differed between the two branches on just 0 ordinary and 4 conservative held pairs. No prospective comparison or release.
