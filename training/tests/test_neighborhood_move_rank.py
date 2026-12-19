from unittest import TestCase

from train_neighborhood_move_rank import scores, train


def row(seed, strict=False, family="paid", stage="early", x=1, lift=1):
    return dict(seed=seed,strict=strict,position=dict(family=family,stage=stage,
        x=[float(x)],rollouts=[[[int(lift<0),24],[int(lift>0),24]]]))


class NeighborhoodRankTest(TestCase):
    def test_no_eligible_neighbors_falls_back_to_ridge(self):
        model=train([row(1),row(2,strict=True),row(3,family="wait",lift=-1)])
        result=scores(row(1),model)
        self.assertEqual(result["neighbors"],result["ridge"])
        self.assertEqual(result["rotated"],result["ridge"])

    def test_same_board_donors_not_counted_twice(self):
        model=train([row(1),row(2,x=2,lift=-1),row(3,x=3)])
        expected=scores(row(4),model)
        model["bank"].append({**model["bank"][0],"residual":100.,"rotated":100.})
        self.assertEqual(expected,scores(row(4),model))

    def test_permutation_preserves_each_fit_stratum(self):
        model=train([row(1),row(2,x=2,lift=-1),row(3,strict=True,lift=-1)])
        pool=model["bank"]
        self.assertEqual(pool[0]["rotated"],pool[1]["residual"])
        self.assertEqual(pool[1]["rotated"],pool[0]["residual"])
        self.assertEqual(pool[2]["rotated"],pool[2]["residual"])

    def test_query_outcomes_cannot_influence_prediction(self):
        model=train([row(1),row(2,x=2,lift=-1)])
        self.assertEqual(scores(row(3,lift=1),model),scores(row(3,lift=-1),model))
