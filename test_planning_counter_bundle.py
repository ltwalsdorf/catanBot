from copy import deepcopy
from dataclasses import replace
import unittest
from simulator import Action,Game
from planning_counter_bundle import options,policy

from test_planning_opening_tempo import cfg

class CounterBundleTests(unittest.TestCase):
    def game(self):
        g=Game(9095000)
        for _ in range(16):g.step(g.legal_actions()[0])
        g.dice=iter([4]);g.step(Action("roll"))
        for p in range(4):g.transfer(None,p,(1,1,1,1,1))
        g.step(Action("offer",(1,(1,0,0,0,0),(0,1,0,0,0))))
        b=policy(29,1,cfg())
        b.last_certificate=();b.last_winning_quote=()
        b.beliefs=lambda seat: {(2,2,2,2,2):1.0}
        b.own_value=lambda *args: 1.0
        b.rival_terms=lambda *args,**kwargs: (.6,.01)
        b.assess=lambda *args: (False,True)
        return g,b

    def test_actual_counter_keeps_recipient_give_and_premium(self):
        g,b=self.game();v=g.view()
        a=Action("counter",(0,(0,1,0,0,0),(1,0,1,0,0)))
        rows=options(b,v,a)
        self.assertTrue(rows)
        for x,*_ in rows:
            g.validate(x)
            self.assertEqual(x.args[:2],a.args[:2])
            self.assertEqual(sum(x.args[2]),sum(a.args[2]))
            self.assertNotEqual(x.args[2],a.args[2])

    def test_does_not_alter_non_counter_and_protected_cases(self):
        g,b=self.game();v=g.view();a=Action("counter",(0,(0,1,0,0,0),(1,0,0,0,0)))
        self.assertFalse(options(b,v,Action("reject")))
        self.assertFalse(options(b,replace(v,scores=(9,3,3,3)),a))
        b.last_certificate=(Action("confirm"),)
        self.assertFalse(options(b,v,a))

    def test_public_only_alternatives(self):
        g,b=self.game();v=g.view();copy=deepcopy(g);other=2
        copy.players[0].cards[0]-=1;copy.players[0].cards[4]+=1
        copy.players[other].cards[4]-=1;copy.players[other].cards[0]+=1
        self.assertEqual(v,copy.view())
        a=Action("counter",(0,(0,1,0,0,0),(1,0,0,0,0)))
        self.assertEqual(options(b,v,a),options(b,copy.view(),a))
