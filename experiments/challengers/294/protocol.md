# Challenger 294: full-game rollout teacher

This is a diagnostic for whether terminal rollout search can supply a useful
teacher for legal move ranking. The prior fixed two-move experiment did not beat
either control under either trade style. This probe compares legal first moves
from several project families and leaves all later choices to the reference
policies. It does not turn hidden simulator state into a production input.

## Locked design

- Source: Robust Evolution 70 against the pinned incumbent, Graph Imitation and
  Frozen Planning opponents, ordinary and conservative-trader regimes.
  Use 24 fresh board seeds per regime and all four focal seats. Opponent orders
  cycle through all six permutations. Four six-board blocks per regime assign
  the last block to audit; no board appears in both development and held data.
  A game contributes its first eligible decision in its assigned menu stratum
  (city, settlement or economy without either available), or none at all.
- Reuse the existing stratified legal menu, with the anchor first and remaining
  options ranked by the incumbent's prior. This covers city, settlement,
  development purchase, road, bank and end, when legal and retained in the
  capped menu. Skip trade, near-winning visible scores and certified wins.
- Start from matched cloned state and run the candidate and anchor to the
  actual terminal winner on each of 16 IID 2d6 tapes. Do not expose opponent
  hands, development cards, or branch outcomes as runtime features. The labels
  are conditional on exact original simulator state and opponent policies,
  holding latent state fixed as dice vary. This is a single intervention,
  not an evaluation of repeatedly invoking the teacher in a match.
- Deep teacher ranks options on tapes 0–7; shallow ranks the same menu on
  tapes 0–1. Both use incumbent-first deterministic ties. Score decisions
  against the exact anchor on two unused halves, tapes 8–11 and 12–15.
  To isolate allocation under an equal proposal budget, on menus with at
  least four options also compare two actions × four tapes against four
  actions × two tapes. Both pay for eight terminal proposal branches.
- Before distillation, the deep teacher must make at least eight held
  interventions in each regime, beat the incumbent in both halves of each,
  and be nonnegative vs the shallow teacher in both halves of each. Net wins
  count all realized menus, including ties and decisions that keep the anchor.
  Board bootstrap intervals describe sampling variation in the pilot; six held
  boards per regime do not establish a release-level effect. Only a frozen
  student evaluated prospectively through standard validation could qualify.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
A=experiments/challengers/294/challenger-294-terminal-teacher
python -m training collect_search_teacher --boards 24 --workers 7 --seed 31347000 --output "$A.json"
python -m training audit_search_teacher "$A.labels.json.gz" "$A.audit.json"
```

## Outcome

Completed 192 source games, 147 legal-choice contexts and 8,048 terminal
continuations. Held menus: 16 ordinary and 21 strict across six boards each.
The eight-tape teacher changed eight moves per regime. Relative to the
incumbent, held continuation wins changed by −4 then +5 in ordinary games
(+1/128; +0.78 percentage points) and −1 then −1 in strict games
(−2/168; −1.19 points). Relative to the two-tape teacher, those halves were
−2 and +3 ordinary, and +1 and −4 strict. These are continuation rates, not
prospective full-game win rates. Equal-budget depth vs breadth disagreed
on 1/6 ordinary and 5/11 strict held menus; the net advantage reversed
between halves in both. No reliable teacher advantage, so no student was
fit on these results and no model entered a release screen.

Label SHA-256: `1769c5817e1e1771e49b1113c5fe5492713c0a72f57ff058569235bce6bf6f30`.
Verified unique matched tape IDs, board-disjoint splits, uniform scheduled
seat/order counts per regime and all 8,048 terminal outcomes. Full suite:
1,062 tests, one skipped.
