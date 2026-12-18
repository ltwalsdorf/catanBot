from types import SimpleNamespace
import unittest

import training
import train_next_turn_settlement_commit as t


class NextTurnSettlementCommitTest(unittest.TestCase):
    def test_direct_payable_target(self):
        action=t.Action("settlement",(4,))
        v=SimpleNamespace(seat=0,actions=[action])
        self.assertEqual(t.project(v,dict(site=4,edge=None)),(action,))

    def test_one_extra_road_requires_both_recipes(self):
        v=SimpleNamespace(seat=0,actions=[t.Action("road",(2,))],hand=t.COSTS["road"])
        self.assertEqual(t.project(v,dict(site=4,edge=2)),())

    def test_held_boards_disjoint(self):
        j=t.schedule(t.BAND)
        self.assertEqual(len(j["fit"]),768)
        self.assertFalse({r[0] for r in j["fit"]}&{r[0] for r in j["hold"]})
