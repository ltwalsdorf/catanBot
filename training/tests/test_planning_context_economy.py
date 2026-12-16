from copy import deepcopy
from dataclasses import replace
import unittest
from planning_context_economy import ARCH,features,permitted,policy
from simulator import Action,Game
from test_planning_opening_tempo import cfg

class ContextEconomyTests(unittest.TestCase):
    def config(self):
        c=cfg()
        warm={k:v for k,v in c["parameters"].items()}
        warm["production"]*=1.24
        c.update(architecture=ARCH,context_economy={"knobs":[1.35,1.25,.8,-.2,.25],"warm":warm})
        return c

    def test_ordinary_context_does_not_mutate_base_weights(self):
        b=policy(42,0,self.config())
        g=Game(9005000)
        immutable=b.policy,b.weights
        v=g.view(); a=b.choose(v)
        self.assertIn(a,v.actions)
        self.assertGreater(b.last_economy_scale,0)
        self.assertEqual((b.policy,b.weights),immutable)
        self.assertGreater(b.economy_slots[5][0].production,b.policy.production)

    def test_ignores_finishing_and_other_protected_phases(self):
        b=policy(42,0,self.config())
        control=policy(42,0,cfg())
        g=Game(9005001)
        for _ in range(16):g.step(g.legal_actions()[0])
        v=g.view()
        self.assertFalse(permitted(v))
        self.assertEqual(control.choose(v),b.choose(v))
        v=replace(v,phase="main",scores=(7,3,2,2),actions=(Action("end"),))
        self.assertFalse(permitted(v))
        v=replace(v,scores=(6,3,2,2),actions=(Action("knight"),Action("end")))
        self.assertFalse(permitted(v))
        v=replace(v,scores=(5,3,2,2))
        self.assertTrue(permitted(v))
        b.cert_queue=(Action("end"),);b.cert_turn=v.turn
        self.assertEqual(b.choose(v),Action("end"))
        self.assertEqual(b.last_economy_scale,0.)

    def test_context_cannot_read_hidden_hands(self):
        g=Game(9005002)
        g.transfer(None,1,(1,0,0,0,0))
        g.transfer(None,2,(0,1,0,0,0))
        x=g.view()
        h=deepcopy(g)
        h.players[1].cards,h.players[2].cards=h.players[2].cards,h.players[1].cards
        self.assertEqual(x,h.view())
        self.assertEqual(features(x),features(h.view()))
        self.assertTrue(0<=sum(features(x))<=3)
