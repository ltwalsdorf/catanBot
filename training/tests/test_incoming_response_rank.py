import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from simulator import Action,Offer
from train_incoming_response_rank import BASE,FEATURES,realize,terms,describe
ZERO=(0,)*5
CLAY=(1,0,0,0,0)
WOOD=(0,1,0,0,0)

class IncomingResponseTest(unittest.TestCase):
    def setUp(self):
        self.v=SimpleNamespace(phase="main",offer=Offer(2,0,WOOD,CLAY),seat=0,scores=(4,6,7,4),
            actions=(Action("accept"),Action("reject"),Action("counter")),turn=27,
            hand=(3,0,1,0,1),hand_sizes=(5,5,3,4),board=SimpleNamespace(ports=()),buildings=(),robber=0)

    def test_accept_terms_are_focal_perspective(self):
        self.assertEqual(terms(self.v,Action("accept")),(CLAY,WOOD))
        self.assertEqual(terms(self.v,Action("reject")),(ZERO,ZERO))
        self.assertEqual(describe(self.v,Action("accept"))[:3],(1,1,0))

    def test_cannot_force_unavailable_accept(self):
        self.v.actions=(Action("reject"),Action("counter"))
        self.assertFalse(realize(None,self.v,Action("reject"),{},0))

    def test_counter_is_literal_and_replay_stable(self):
        c=Action("counter",(2,CLAY,(0,2,0,0,0)))
        with patch("train_incoming_response_rank.production",return_value=[(.1,)*5]*4):
            p=realize(None,self.v,c,{},10)["counter>accept"]
        self.assertEqual(p["actions"][0],["counter",[2,list(CLAY),[0,2,0,0,0]]])
        self.assertEqual(p["actions"][1],["accept",[]])
        self.assertEqual(len(p["x"]),len(FEATURES))
        self.assertGreater(len(FEATURES),len(BASE))

    def test_mismatched_target_or_closeout_excluded(self):
        c=Action("counter",(1,CLAY,WOOD))
        self.assertFalse(realize(None,self.v,c,{},0))
        self.v.scores=(4,9,6,3)
        self.assertFalse(realize(None,self.v,Action("accept"),{},0))
