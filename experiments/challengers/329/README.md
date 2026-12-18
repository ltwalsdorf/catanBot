# Challenger 329: independently replicated menu teacher

**Archived, not released.** A move picked because it did well on three shared futures generally did not justify changing the incumbent. The experiment measured one legal intervention followed by incumbent play, not games played by a deployed challenger.

We used the exact incumbent, Graph Imitation, and Frozen Planning in balanced seat and opponent-order rotations under ordinary and conservative trading. The 384 source games span 48 distinct boards. We froze 80 fitting and 80 held-out menus before terminal simulations. On fit boards, three futures ran across the whole menu. We then used five independent paired futures to compare the discovery winner with the incumbent and, if available, another legal alternative chosen by deterministic hash. Both positive and negative replication outcomes trained the compact and context rankers; discovery outcomes did not enter the regression. On the separate boards the frozen rankers chose before five more paired futures were simulated. This sample includes city and settlement as incumbent choices but has no point-building alternatives to a different family.

- Discovery winners gained 2 ordinary and 7 conservative terminal outcomes on the discovery tapes; on independent replication they lost 15 and 3 versus unchanged play, respectively, across 200 continuations per regime. Against the hash control the differences were +3/145 and −4/170, with both exploratory board-bootstrap intervals including zero.
- The compact ranker never intervened. The context ranker intervened 9 times on ordinary menus (80/200 versus 83/200) and 7 times on conservative menus (64/200 versus 67/200). No full-game screen was opened.
- The audit verifies 2,390 terminal branches and 1,040 distinct random futures, board separation, archived menu identities, and the fitted parameters. The simulator and Pages assets are unchanged.

Reproduce from the parent commit and this job:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_replicated_menu_teacher --output experiments/challengers/329/paired.json
python -m training audit_replicated_menu_teacher experiments/challengers/329/paired.json --output experiments/challengers/329/audit.json
```
