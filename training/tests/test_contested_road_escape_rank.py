"""Coverage and equal-budget controls for the frozen frontier experiment."""
import unittest
from train_contested_road_escape import select, stats


class RoadEscapeRankTests(unittest.TestCase):
    def test_distinct_boards_required_per_market(self):
        def rows(ordinary, strict):
            return [dict(seed=i,order=i%6,seat=s,strict=m,menu=dict(step=s))
                    for m,n in ((False,ordinary),(True,strict))
                    for i in range(n) for s in range(4)]
        self.assertEqual(select(rows(15,13),"fit"),[])
        got=select(rows(15,14),"fit")
        self.assertEqual(len(got),28)
        self.assertEqual(len({(r["strict"],r["seed"]) for r in got}),28)

    def test_equal_budget_can_choose_different_prefix(self):
        data=[dict(strict=t,position=dict(x=[x],delta=d,tapes=[1],
            rollouts=[[[0,20,0,0,0],[1,21,1,1,1]]]))
            for t in (False,True) for x,d in ((1,-4),(-1,-1))]
        r=stats(data,dict(scale=[1],weights=[1]))
        for panel in r.values():
            self.assertEqual(panel["ranker"]["edits"],1)
            self.assertEqual(panel["equal_score"]["edits"],1)
            self.assertEqual(panel["different"],2)
