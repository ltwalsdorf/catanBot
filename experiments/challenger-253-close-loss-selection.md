# Challenger 253: does scoring closer losses improve model selection?

**Rejected on disjoint selection.** This tests a training objective rather than a new in-game rule. An eight-profile half-fraction jointly varies four phase axes around exact Robust Evolution 70: production/draft, road-versus-development allocation, trade terms, and robber/card timing. Every combination of any two axes is balanced. The search does not identify individual causal coefficients. The live architecture, trade-defense settings, and winning-proof machinery are unchanged.

The paired comparison holds the search population, boards, dice mechanics and opponents fixed. The first selector uses wins alone. The second gives an additional three win percentage points of fitness per extra terminal point in a losing game, pooled 75% ordinary and 25% strict. Both selectors must meet the same raw win floors, and disjoint selection is based on raw wins rather than close-loss credit. Losing scores are recorded exactly, excluding winners (who can finish above ten) and unfinished games. This is a conditional statistic: a policy that turns close wins into close losses can make its average loss look better while getting worse.

| Fit profile | Ordinary wins / 168 | Strict wins / 96 |
| --- | ---: | ---: |
| Robust Evolution 70 | 67 | 34 |
| ---- | 62 | 32 |
| --++ | 63 | 35 |
| -+-+ | 76 | 34 |
| -++- | 69 | 36 |
| +--+ | 66 | 31 |
| +-+- | 70 | 32 |
| ++-- | 66 | 32 |
| ++++ | 66 | 36 |

Both selectors locked the same profile, -+-+. In fresh ordinary games it won **105/288 vs 123/288** (-6.25 percentage points; board-paired 95% interval -10.97 to -1.53 pp), despite averaging 6.63 points in losses vs 6.51 for the incumbent. Fresh strict games favored the challenger 42/144 vs 39/144 but did not rescue the ordinary result. All **3,240** selection and fitting games finished, with four focal seats and six permutations across strong opponents (exact incumbent, Graph Imitation, Frozen Planning). No promotion panels opened. The test gives no reason to give close losses extra selection credit, and is not evidence that other auxiliary objectives cannot work.

The fresh descriptive audit (seed 27255500) paired 72 ordinary and 72 strict games per arm, with no censoring. The candidate won 31 vs 30 ordinary and 18 vs 21 strict. Across boards/seats where both policies lost, the candidate scored four more combined points over 33 ordinary pairs and eleven fewer over 47 strict pairs. This subset check is descriptive, not a causal estimate or a second chance at the selection gate.

The staged native Play interface ran 16 legal four-player games with the 1,122-byte diagnostic model across all human seats; opponents' resource and development cards stayed hidden. Full suite: 948 tests, one skip. No changes to the deployed site or runtime.
