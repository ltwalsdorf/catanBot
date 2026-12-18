# Challenger 330: learn when the first road should point toward a port

**Archived, not released.** The terminal-only ranker won 188/432 ordinary games versus the incumbent's 187/432 (+0.23 percentage points, below the 1.50-point screening gate). It won 49/144 against conservative opponents versus 44/144 (+3.47 points; paired interval includes zero). No games were unfinished. The first road changed in 219 ordinary and 80 conservative games. No mirror or final screen was run.

Rather than always pointing out, the experiment ranked all legal first roads from actual incumbent openings, modeling port and inland sites, production, diversity, and the original action score. We learned from 144 fitting games across 18 boards, reserved 96 games across 12 different boards, and compared the choices on three paired futures per opening. The terminal head fit wins alone; the joint head put 25% weight on paying to build a settlement at a candidate port site within the first 24 global turns (six rounds). The auxiliary label did not count the second free settlement and is not proof that the paid settlement was built using the exact original path.

The joint head reached more targeted ports on untouched ordinary boards (18 vs 9/144) but won 49 vs 50. The terminal head won 53 vs 50 ordinary and 55 vs 52 conservative in this small diagnostic; both board-block intervals included zero. The terminal head therefore received a separate screen using fresh native complete games. That runtime allowed only a first free road substitution and preserved the rest of the incumbent.

The audit checks 1,764 simulation branches, 720 distinct fitting/diagnostic futures, and all 1,152 native screen games. Every screened challenger and incumbent played the same seed, seat and rival order in its matched pair; the benchmark incorporated the exact incumbent, Graph Imitation and Frozen Planning.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m training train_first_road_outcome_rank --output experiments/challengers/330/paired.json
python -m training screen_first_road_outcome_rank experiments/challengers/330/paired.model.json --output experiments/challengers/330/screen.json
python -m training audit_first_road_outcome_rank experiments/challengers/330/paired.json --screen experiments/challengers/330/screen.json --output experiments/challengers/330/audit.json
```
