from copy import deepcopy
from dataclasses import replace
import unittest
from simulator import Action,Game
from planning_trade_partner import ARCH,FEATURES,features,options,policy
from test_planning_opening_tempo import cfg

class PartnerTests(unittest.TestCase):
    def game(self):
        g=Game(9065000)
        for _ in range(16):g.step(g.legal_actions()[0])
        g.dice=iter([4]);g.step(Action("roll"))
        g.transfer(None,0,(1,1,1,1,1))
        g.transfer(None,1,(1,1,1,1,1))
        g.transfer(None,2,(1,1,1,1,1))
        g.transfer(None,3,(1,1,1,1,1))
        return g

    def test_fixed_price_recipient_options_validate(self):
        g=self.game();v=g.view();b=policy(29,0,cfg())
        b.last_certificate=();b.last_winning_quote=()
        b.beliefs=lambda seat: {(1,2,2,1,1):1.0}
        give=(1,0,0,0,0);take=(0,1,0,0,0)
        a=Action("offer",(1,give,take))
        rows=options(b,v,a)
        self.assertTrue(rows)
        for out,x,p,q in rows:
            g.validate(out)
            self.assertNotEqual(out.args[0],a.args[0])
            self.assertEqual(out.args[1:],(give,take))
            self.assertEqual(len(x),len(FEATURES))

    def test_policy_never_adjusts_certified_or_response(self):
        g=self.game();v=g.view();b=policy(5,0,cfg())
        a=Action("offer",(1,(1,0,0,0,0),(0,1,0,0,0)))
        b.last_certificate=();b.last_winning_quote=(a,)
        self.assertFalse(options(b,v,a))
        b.last_winning_quote=()
        self.assertFalse(options(b,replace(v,scores=(8,3,3,3)),a))
        g.step(a)
        self.assertFalse(options(b,g.view(),a))

    def test_inference_uses_only_observations(self):
        g=self.game();v=g.view();b=policy(9,0,cfg())
        h=deepcopy(g)
        h.players[1].cards[0]-=1;h.players[1].cards[4]+=1
        h.players[2].cards[4]-=1;h.players[2].cards[0]+=1
        self.assertEqual(v,h.view())
        args=(2,(1,0,0,0,0),(0,1,0,0,0))
        self.assertEqual(features(b,v,*args),features(b,h.view(),*args))
