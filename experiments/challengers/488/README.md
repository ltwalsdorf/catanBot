# Ch488: Matched continuations for the frozen contested-road alternative

The Ch487 topology, paid move and quality filter are unchanged. Repeat the source census on 144 independent fit boards and 144 independently seeded held boards, all seats, six balanced rival orders and exact Robust Evolution 70, Graph Imitation and Frozen Planning rivals, both markets. Seeds are 50747000 and 50749000. The frozen selection admits one menu per board per market, with separate fit and held quotas, and uses matched independent dice and deck continuation tapes from the same legal prefix. Fit a terminal-delta ridge ranker; compare with incumbent, fixed alternate and an equal-edit incumbent-score control.

Held conditional wins, out of 96 continuations per policy in each market:

| Market | Incumbent | Fixed alternate | Equal-edit score | Ranker |
|---|---:|---:|---:|---:|
| Ordinary | 43 | 35 | 43 | 43 |
| Conservative | 35 | 30 | 35 | 34 |

The fixed alternate improved next-roll site liveness (ordinary 73/93 to 95/95, conservative 92/95 to 95/95) but barely changed actual builds (11 to 12 ordinary, 22 to 21 conservative within the observed continuation window). The fitted ranker made zero ordinary edits and one conservative edit. No advancement; these are conditional terminal outcomes, not full-game win rates. No public model or site files changed.

Reproduce from the root with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training train_contested_road_escape --output experiments/challengers/488/paired.json
    python -m training train_contested_road_escape --output experiments/challengers/488/paired.json --audit
