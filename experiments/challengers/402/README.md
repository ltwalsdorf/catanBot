# Challenger 402: late-game rival selection

When an opponent first reaches seven visible points, learn whether to retain incumbent behavior, focus on the same threat for a short window, or update the target as the board changes. The public threat score considers points, production, card counts, and played Knights. For up to 20 global turns, the two alternative policies can switch robber moves toward the target without sacrificing too much overall production denial, or refuse to help the target once they reach eight visible points. The trade override leaves immediately affordable purchases and point builds alone and cannot interrupt a winning sequence.

48 fitting and 72 disjoint held boards, all four seats and six opponent orders in both trading styles. The three policies shared a prefix and dice schedule (2,880 complete games). The learned assignment is compared with fixed arms and assignments shuffled within seat, order and style.

| Held games | Incumbent | Fixed target | Updating target | Learned |
| --- | ---: | ---: | ---: | ---: |
| Ordinary, 288 | 110 | 112 | 112 | 110 |
| Conservative, 288 | 89 | 89 | 89 | 89 |

The trained selector changed moves in only seven ordinary and four conservative held matches, with no terminal win changes. The fixed arms did change play in 55–64 matches per lineup, but overwhelmingly through the robber: only four or five of each arm's held changes per lineup were trade refusals, and none were confirmation cancellations. This does not validate a negotiation policy. Neither fixed arm cleared the preliminary gate against the incumbent; the learned selector did not beat matching shuffled assignments. No release.

`OPENBLAS_NUM_THREADS=1 python -m training train_multi_family_threat --output experiments/challengers/402/paired.json`

`OPENBLAS_NUM_THREADS=1 python -m training audit_multi_family_threat experiments/challengers/402/paired.json`
