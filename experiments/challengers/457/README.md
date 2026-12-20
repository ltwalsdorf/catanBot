# Challenger 457: Commit to the build after a maritime exchange

Earlier rankers evaluated mostly single moves. This diagnostic tests an executable two-move plan instead: make a legal bank or port exchange, then place a newly funded city, settlement, or road to a new settlement site immediately afterward. The latter option must add legal settlement access. The bank card requested and the exact build site are fixed before seeing simulated outcomes.

The census follows unmodified Robust Evolution 70 until a candidate position. It uses only the acting player's hand, legal moves and public state for proposal scoring and ranking. It excludes positions with an available point build, threats at nine points, current award flips, and certified winning plans. The incumbent's winning-plan protection is checked again live after the exchange. Every forced build is checked against the simulator's actual legal moves.

Three matched arms use exactly the same sampled future: the literal incumbent move, the exchange alone followed by incumbent play, or the same exchange plus a committed build. The second arm separates the value of making the exchange from the extra value of following through. When commitment makes no change, the two branches must replay identically. One compact ridge model fits terminal-win differences relative to the natural action and chooses between the three arms with a fixed margin. These are diagnostics at sampled decisions, not prospective policy win rates.

The fit and held board bands each have 72 boards, all four focal seats and six balanced rival orders. Ordinary and strict traders each field exact Robust Evolution 70, Graph Imitation and Frozen Planning rivals. Menus are chosen without observing outcomes, with distinct boards per stage and lineup within a fold; held boards cannot influence fitting.

```sh
python -m training train_maritime_build_commit_rank --output experiments/challengers/457/paired.json
python -m training audit_maritime_build_commit_rank --input experiments/challengers/457/paired.json --output experiments/challengers/457/paired.audit.json
```

## Results

- Fit census unique boards with menus (ordinary early/later, strict early/later): 68, 67, 66, 63.
- Fit, ordinary: 16 menus ({'road': 6, 'settlement': 6, 'city': 4}), 96 matched tapes; natural / swap only / commit / fitted 55 / 54 / 55 / 58 wins. The planned build changed the policy's actual choice on 30 tapes, spanning 5 menus. The fitted selector chose swap only on 0 menus and the committed plan on 2.
- Fit, strict: 16 menus ({'road': 6, 'settlement': 5, 'city': 5}), 96 matched tapes; natural / swap only / commit / fitted 45 / 43 / 44 / 45 wins. The planned build changed the policy's actual choice on 18 tapes, spanning 3 menus. The fitted selector chose swap only on 0 menus and the committed plan on 0.
- Hold census unique boards with menus (ordinary early/later, strict early/later): 66, 66, 69, 62.
- Hold, ordinary: 12 menus ({'road': 6, 'settlement': 4, 'city': 2}), 96 matched tapes; natural / swap only / commit / fitted 49 / 55 / 53 / 49 wins. The planned build changed the policy's actual choice on 24 tapes, spanning 3 menus. The fitted selector chose swap only on 0 menus and the committed plan on 1.
- Hold, strict: 12 menus ({'settlement': 3, 'road': 6, 'city': 3}), 96 matched tapes; natural / swap only / commit / fitted 36 / 36 / 34 / 35 wins. The planned build changed the policy's actual choice on 32 tapes, spanning 4 menus. The fitted selector chose swap only on 0 menus and the committed plan on 4.

Decision: No advancement from diagnostic. No deployment or changes to the live bot. Terminal continuations from selected decisions do not establish whole-game strength.
