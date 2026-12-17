import unittest
from simulator import Action
import training
import train_standing_move_rank as t


class StandingRankTest(unittest.TestCase):
    def test_legal_cross_family_runner_up_survives_same_family_top(self):
        a,b,c=Action("road",(1,)),Action("road",(2,)),Action("buy")
        self.assertEqual(t.choose_direct([a,b,c],a,{a:1.,b:1.2,c:1.15}),(c,True))

    def test_no_runner_up_below_margin(self):
        a,b=Action("road",(1,)),Action("buy")
        self.assertEqual(t.choose_direct([a,b],a,{a:1.,b:1.01}),(None,False))

    def test_insufficient_stratum_cancels_labels(self):
        counts,selected=t.schedule({"fit":[],"hold":[]})
        self.assertFalse(selected)
        self.assertEqual(counts["fit"]["False"]["close:expand"],0)
