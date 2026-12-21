# 473: Spread or repeat paired training rollouts?

At a fixed simulator budget, compare shallow labels from more decisions
against deeper labels from fewer decisions. Both rankers use the same
public features and ridge penalty. The pinned Ch462 re-encoding of the
original fitting partitions of Ch455, 456, 458, 459, and 460 provides 176
menus, all with six independent matched tapes. No earlier held labels
enter model fitting.

The wide arm uses three tapes per menu on all 176 menus. The deep arm uses
six per menu on 88 selected menus. Allocate by study, trade regime and
action count to match actual terminal-branch cost, not only tape count.
Complementary assignments exchange which board/menu groups and tape
halves are used, with four deterministic orderings. Repetition zero is
the predeclared candidate; the other seven are sensitivity checks on the
same held schedules, not independent replications. The full-data arm is
a higher-cost reference. An equal-edit comparator measures ranking
differences separately from willingness to change the incumbent move.

Fresh held boards use both trading regimes, all focal seats and six
balanced rival orders. The action set is road, buy, bank and end. Legal
point builds and certified wins remain outside intervention scope.
The product of prediction residuals on two independent held tape
halves estimates prediction error less the variance of the sampled
terminal outcomes. Count these outcomes as conditional rollouts only,
not complete game win rates.

```sh
python -m training train_board_tape_budget --output experiments/challengers/473/paired.json
python -m training audit_board_tape_budget --input experiments/challengers/473/paired.json --output experiments/challengers/473/audit.json
```

## Results

Both allocations spent 1,248 terminal simulations per assignment.
The archival fitting corpus spans 144 unique boards. The fresh census
covered all 60 boards in each stage and market; 24 held menus used eight
matched tapes each, for 384 terminal continuations.

Predeclared assignment zero, conditional wins out of 96 per market:

| Market | Natural | Always alternate | Wide | Deep | Deep, equal edits | Full data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 62 | 60 | 62 | 64 | 63 | 62 |
| Strict | 50 | 45 | 50 | 50 | 50 | 50 |

Wide tied the natural decision in all eight assignments in both markets.
Against equal-edit Deep it ranged from one fewer to four more ordinary
wins, and tied all eight in strict. Average cross-tape loss favored Wide
over Deep in both markets, but Wide did not improve on predicting no
difference in ordinary. The finite-sample cross-tape estimates can be
negative. This shows no reliable decision gain to take to prospective
validation. No release. The audit re-encoded one archived menu per source
study and replayed four held menus exactly. 1,541 tests ran, one skipped.
