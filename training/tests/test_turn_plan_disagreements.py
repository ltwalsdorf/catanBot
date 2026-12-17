import unittest
from types import SimpleNamespace

import training
from collect_turn_plan_disagreements import second_moves, COMPACT
from simulator import Action


class TurnPlanDisagreementTest(unittest.TestCase):
    def test_port_second_move_must_have_strict_discount(self):
        a,b=Action("bank",(1,0)),Action("bank",(2,0))
        br=SimpleNamespace(legal_actions=lambda:[a,b],rate=lambda seat,r:2 if r==1 else 4)
        base=SimpleNamespace(actor=0,rate=lambda seat,r:4)
        self.assertEqual(second_moves(base,SimpleNamespace(game=br),None,"port_bank",set()),[(a,2,0)])

    def test_point_must_be_new(self):
        a,b=Action("city",(4,)),Action("settlement",(6,))
        br=SimpleNamespace(legal_actions=lambda:[a,b,Action("end")])
        self.assertEqual(second_moves(SimpleNamespace(actor=0),SimpleNamespace(game=br),None,"bank_point",{a}),[(b,0,0)])
        self.assertEqual(len(COMPACT),15)
