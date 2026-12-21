# Ch514: repeat-policy teaching on paid move pairs

Use Ch511's legal paid-only proposals. Keep the first occurrence for each unordered paid pair (bank/buy, bank/road, buy/road) only when an unmodified source game later offers the same pair on a distinct focal turn. The natural later comparison confirms sampling support; it is not a fixed move injected into counterfactual games. All features use the first decision only, and this deliberately selected population is not representative of all first menus.

Each prefix has four terminal continuations on every matched chance tape: incumbent first or alternate first, crossed with a natural continuation or a continuation that makes exactly one alternate at the first later legal matching pair. The repeat trigger re-evaluates the current observations and protected finish guards, so it can fire on a different turn or fail to occur. Missing repeats are retained in the counts. Both heads have identical features, regularization, positions and tapes. Natural-label head learns the first intervention's terminal win difference under incumbent continuation. Repeat-teacher head fits the mean of that contrast and the separately paired contrast under the one-later-swap continuation. Compare held selection under both continuations, matching edit count within market and paid pair.

Prespecified folds: 84 separate boards each, starting 53347000 and 53349000; four seats, six orders, actual Robust Evolution 70, Graph Imitation and Frozen Planning; ordinary and conservative trades. Quotas of eight fit and six held menus per paid pair and market use distinct boards within each market. The audit replays each pair in both markets and folds. These are conditional simulations on selected menus, not prospective full-game win rates or a release comparison.

## Outcome

All pair-by-market cells met quota. The rarest repeated pair, buy/road, was seen on 11 ordinary and 10 conservative fit boards and 20 ordinary and 16 conservative held boards. Sampled 48 fit and 36 held menus; 576 shared tape sets generated 2,304 terminal branches. Held later swaps fired in 76/144 and 73/144 ordinary continuations after natural and alternate first actions, respectively; conservative counts were 75/144 and 73/144. Non-firing cases stayed in the comparison.

Held natural / always alternate / natural-label head / equal natural-label head / repeat-teacher head, all out of 144 tapes per market and continuation:

| Continuation | Ordinary | Conservative |
|---|---|---|
| Natural | 62 / 65 / 64 / 64 / 64 | 68 / 62 / 68 / 68 / 69 |
| One later swap | 61 / 58 / 62 / 62 / 62 | 69 / 66 / 70 / 71 / 69 |

The teacher selected the same ordinary menus as its equal-edit control; in the conservative market its alternative choices gave mixed conditional results. No full-game screen or release. The training suite ran 1,652 tests with one skip.
The archive audit verified identical sampled menu/library files, disjoint board and tape sets, recorded fits and results, and 12 exact replay checks across market, pair and fold.
