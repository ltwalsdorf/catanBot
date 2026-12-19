from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import train_lost_frontier_followup as lab


class LostFrontierTest(TestCase):
    def test_loss_requires_new_opponent_building(self):
        site=0
        near=lab.NEIGHBORS[site][0]
        v=SimpleNamespace(seat=0,buildings=[None]*54,roads=())
        v.buildings[near]=(1,1)
        with patch.object(lab,"access",return_value=(5,)):
            self.assertEqual(lab.public_loss({"sites":(site,5),"rival":set()},v),({5},[site]))
            self.assertEqual(lab.public_loss({"sites":(site,5),"rival":{near}},v),({5},[]))
            v.buildings[near]=(0,1)
            self.assertEqual(lab.public_loss({"sites":(site,5),"rival":set()},v),({5},[]))

    def test_one_board_cannot_fill_several_independent_seats(self):
        rows=[dict(seed=1,seat=i,order=0,strict=b,position={"x":[]})
              for i in range(4) for b in (True,False)]
        self.assertEqual(lab.select(rows,"fit"),[])

    def test_gate_needs_signal_in_both_styles_and_both_tape_halves(self):
        good=dict(pooled_edits=5,pooled_lift=4,always_lift=1,pooled_first=1,pooled_second=3)
        self.assertTrue(lab.gate({"0":good,"1":good}))
        self.assertFalse(lab.gate({"0":good,"1":{**good,"pooled_first":-1}}))
