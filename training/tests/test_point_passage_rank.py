import unittest

from train_point_passage_rank import gate, milestone, passage


class PointPassageTests(unittest.TestCase):
    def test_competing_milestones_use_each_players_starting_score(self):
        base=(6,4,2,5)
        self.assertIsNone(milestone(base,(7,5,3,6),0))
        self.assertEqual(milestone(base,(8,5,3,6),0),1)
        self.assertEqual(milestone(base,(7,5,4,6),0),-1)
        self.assertEqual(milestone(base,(8,5,4,6),0),0)

    def test_passage_discounts_late_events_without_rewarding_censoring(self):
        self.assertEqual(passage([0,20,1,0]),1.)
        self.assertEqual(passage([0,30,-1,6]),-.5)
        self.assertEqual(passage([1,18,None,None]),0.)
        self.assertEqual(passage([0,20,0,3]),0.)

    def test_gate_requires_actual_terminal_gain_over_equal_edit_control(self):
        w=dict(natural=[2,2],always=[2,2],binary=[2,2],equal=[2,2],passage=[3,3])
        g={"0":{"different":2,"wins":w}, "1":{"different":2,"wins":w}}
        self.assertTrue(gate(g))
        g["1"]["wins"]={**w,"equal":[3,3]}
        self.assertFalse(gate(g))
