import unittest
import training
import train_late_purchase_race as t


class LatePurchaseRaceTest(unittest.TestCase):
    def test_rival_finish_not_equal_to_later_loss(self):
        self.assertEqual(t.value({"win":0,"early":"rival_finish"},.30),-.30)
        self.assertEqual(t.value({"win":0,"early":"next_focal_turn"},.30),0.)
        self.assertEqual(t.value({"win":1,"early":"focal_finish"},.30),1.)

    def test_ranker_changes_only_when_signed_advantage_clears_margin(self):
        m={"scale":[1.],"beta":[.4]}
        self.assertEqual(t.select({"x":[.1],"anchor":0},m),1)
        self.assertEqual(t.select({"x":[.01],"anchor":0},m),0)
        self.assertEqual(t.select({"x":[-.1],"anchor":1},m),0)
        self.assertEqual(t.select({"x":[-.01],"anchor":1},m),1)

    def test_alternative_report_has_competing_events_and_disagreements(self):
        o=dict(win=0,early="rival_finish")
        b=dict(win=1,early="focal_finish")
        z={"menu":{"group":"point","anchor":0},"row":{"job":[4,0,0,False]},
           "outcomes":[[o,b],[b,o]]}
        s=t.metrics([z],{})["alternatives"]["false:point"]
        self.assertEqual((s["buy_only_win"],s["other_only_win"],s["boards"]),(1,1,1))
        self.assertEqual(s["buy:focal_finish"],1)
        self.assertEqual(s["other:rival_finish"],1)
