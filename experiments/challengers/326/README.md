# Challenger 326: terminal move values across two continuation policies

The question is whether an economic action that helps under one follow-up policy still helps under another. At actual Robust Evolution 70 positions, an observer-only Winning Offer 55 predecessor receives the focal seat's same legally observed history. It supplies an exact legal proposal that must differ from the incumbent's action family. It does not affect the source trajectory or receive opponents' private cards. The collector does not substitute during offers, protected queues, or immediate closeouts.

Each admitted comparison uses six matched future tapes for both legal actions and both focal continuations. In the predecessor continuation the observer is explicitly rebound to the replacement focal bot after reconstructing its observations; opponents and opponent policies are unchanged. The predecessor's action history is not independently rolled out before the fork: it has observed actual incumbent play, rather than assuming it previously made its own moves. All branches must finish naturally.

Two ridge heads estimate the action's terminal advantage relative to the literal anchor **within** that head's own continuation. A frozen selector must clear the same margin in both heads, without guessing which tail the game follows. Compare with the incumbent-tail-only selector and always choosing the teacher move. A diagnostic win is not a full playing-policy release qualification. Fit/hold are disjoint balanced board panels under both ordinary and conservative trading.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_two_tail_rank --output experiments/challengers/326/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_two_tail_rank experiments/challengers/326/paired.json experiments/challengers/326/audit.json
```

## Held results

The coverage rule selected two directions: road to end and road to development purchase. The 768-game source census yielded 62 fitting positions and 41 held positions, with 2,472 complete terminal branches across both continuations.

| Traders / focal continuation | Anchor | Always teacher | Incumbent-head selector | Both-head selector |
|---|---:|---:|---:|---:|
| Ordinary / incumbent | 59/132 | 58/132 | 61/132 | 58/132 |
| Ordinary / predecessor | 53/132 | 56/132 | 56/132 | 52/132 |
| Conservative / incumbent | 49/114 | 46/114 | 47/114 | 48/114 |
| Conservative / predecessor | 44/114 | 38/114 | 43/114 | 43/114 |

Only three ordinary positions and no conservative positions showed positive empirical action effects under both tails. Fourteen in each regime tied under at least one tail. The both-head selector did not beat its anchor in any cell. No prospective screen or public release. The independent audit reproduced the matches and fit; the full test suite ran 1,160 tests with one skip.
