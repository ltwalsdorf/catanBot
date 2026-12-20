# Challenger 425: preserving resource flexibility when choosing whether to end

At the first eligible natural End decision per source game, compare End, the incumbent's highest-scored legal paid alternative, and the near-score alternative from another action family that keeps more flexible resources. The reserve score sums up to two copies of each resource left after payment, then subtracts the number of cards above seven. It favors a diversified usable hand rather than hoarding one resource. The challenger must strictly beat the score proposal on reserve score, and both alternatives must be within seven points of End in the incumbent's scorer. Protect winning certificates and exclude public scores of nine or more. Ch424 found that widening this bound does not add End menus; this test instead changes which option is tested within those menus. Unlike Ch417, reserve is a deterministic after-payment hand feature, not a roll-based forecast, and this protocol does not require three competing spend alternatives.

Use fresh board-disjoint fit and held samples, seat/order/stage balancing, and ordinary and conservative trading. Rivals are exact Robust Evolution 70, Graph Imitation and Frozen Planning. Fit two heads sharing feature definitions and budgets, one for each proposal, with no trading-regime flag as model input. Each triplet uses the same future dice, remaining deck, and theft stream; only the first action differs. To advance, the reserve head must edit at least six menus per style, disagree with the score head at least six times, beat the anchor and all simpler controls by two or more wins, and avoid a loss on either tape half in both styles. This is not a full-game release test.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training train_wait_reserve_rank --output experiments/challengers/425/paired.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training audit_wait_reserve_rank --input experiments/challengers/425/paired.json --output experiments/challengers/425/audit.json
```

## Result

The 90 fit boards supplied 720 natural source trajectories. Only eight ordinary and seven conservative boards contained an eligible End position with a different-family spend that both stayed inside the score band and improved the reserve score. Both missed the predeclared minimum of 18 independent boards. No model was fitted, no held-out boards were opened, and there is no claim about whether retaining a flexible hand improves wins. No release or Pages changes.
