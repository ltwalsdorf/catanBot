from random import Random
import unittest
from board import Board, NEIGHBORS
from planning_draft_city_reinvestment import cycle, payouts, route, settings


class DraftCityReinvestmentTest(unittest.TestCase):
    def test_cycle_preserves_integer_dice_mass_and_clips_only_excess(self):
        ans=dict(cycle((0,0,0),(((0,0,0),35),((1,1,1),1)),(1,2,1)))
        self.assertEqual(sum(ans.values()),36**4)
        self.assertEqual(ans[(0,0,0)],35**4)
        self.assertEqual(ans[(1,1,1)],4*35**3)
        self.assertTrue(all(x<=a and y<=b and z<=c for x,y,z in ans for a,b,c in [(1,2,1)]))

    def test_upgrade_is_same_first_city_but_never_degrades_later_buy(self):
        b=Board.generate(Random(221))
        improved=False
        for second in range(13,26):
            if second not in NEIGHBORS[8]:
                base=route(b,8,second,False)
                full=route(b,8,second,True)
                self.assertEqual(base[0],full[0])
                self.assertLessEqual(base[1],full[1])
                self.assertLessEqual(full[1],full[0])
                improved|=full[1]>base[1]
        self.assertTrue(improved)
        self.assertEqual(sum(m for _,m in payouts(b,(8,19,19))),36)

    def test_boolean_and_finite_checkpoint_validation(self):
        for cfg in ({"upgrade":1,"weight":8},{"upgrade":False,"weight":float("nan")},{"upgrade":True,"weight":13}):
            with self.assertRaises(ValueError):
                settings(cfg)
