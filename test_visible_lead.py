import unittest
from dataclasses import replace

from planning_visible_lead import BUY,configure,pressure,shuffled
from simulator import Action,Game

class VisibleLeadTests(unittest.TestCase):
    def fixture(self):
        g=Game(900)
        g.turn=12;g.phase="main"
        g.buildings[0]=(0,1);g.buildings[10]=(0,1);g.buildings[34]=(0,1)
        g.buildings[25]=(1,1);g.buildings[48]=(1,2)
        g.transfer(None,0,(0,0,1,2,3))
        return g.view()

    def test_point_or_buy_must_be_legal_and_compete(self):
        v=self.fixture()
        a=Action("city",(0,))
        self.assertIn(a,v.actions)
        self.assertIn(BUY,v.actions)
        x=pressure(v,a)
        self.assertGreater(x,0.)
        self.assertIsNone(pressure(replace(v,hand=(0,0,1,3,4)),a))
        self.assertIsNone(pressure(replace(v,phase="roll"),a))
        self.assertIsNone(pressure(v,a,True))

    def test_hidden_points_are_not_public_lead_and_no_late_override(self):
        v=self.fixture();a=Action("city",(0,))
        self.assertIsNone(pressure(replace(v,development=(("point",1),)),a))
        self.assertIsNone(pressure(replace(v,scores=(8,7,4,3)),a))
        x=pressure(v,a)
        self.assertGreaterEqual(pressure(replace(v,development_sizes=(0,2,3,2)),a),x)

    def test_randomized_control_is_stable_and_bounded(self):
        self.assertFalse(shuffled(7,16,0.))
        self.assertTrue(shuffled(7,16,1.))
        self.assertEqual(shuffled(18,32,.5),shuffled(18,32,.5))
        with self.assertRaises(ValueError):configure(dict(mode="state",cut=float("inf"),rate=.5))
        with self.assertRaises(ValueError):configure(dict(mode="direct",cut=1.,rate=.5))

if __name__=="__main__": unittest.main()
