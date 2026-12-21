# Ch492: Fit weights from first legal menu prevalence

From actual incumbent trajectories, compare bank/road/end with its top incumbent-scored distinct alternative among those families; skip winning sequences and states with a legal city or settlement. Census the first eligible menu for each source game separately from all eligible menus. Fit only on the first menus, with six initial positions per direction per market, distinct boards, and directions selected by common fit-only coverage. Compare ordinary ridge weighting with matching empirical fit first-menu prevalence within each market. Keep equal market mass, the same feature scale, tapes and regularization. Held selection is independent of direction frequencies among the supported directions.

84 fit and 84 held boards, seeds 51147000/51149000; all four focal seats and balanced six orderings of exact incumbent, Graph Imitation and Frozen Planning among actual opponents. 1,344 source trajectories. The three supported directions were road-to-end, bank-to-end and end-to-bank, in that order by common board coverage. Their first-menu counts on the fit panel were 159/108/43 ordinary and 141/123/44 conservative. Later eligible decisions had different prevalence (all positions: 1,007/1,037/319 and 962/1,013/316). No purchase changes were tested.

36 fit and 32 held menus, 472 matched tapes, 944 conditional terminal continuations. Held natural/fixed alternate/balanced/equal-edit/prevalence wins out of 128 in each market: ordinary 37/39/39/39/39; conservative 58/51/57/57/57. The weighting adjustment selected exactly the same three held edits per market as both controls. No advancement or claim about full-game performance.

Reproduce from repository root with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1:

    python -m training train_first_menu_prevalence_rank --output experiments/challengers/492/paired.json
    python -m training train_first_menu_prevalence_rank --output experiments/challengers/492/paired.json --audit
