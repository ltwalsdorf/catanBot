import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from board import EDGES
from fit_road_payback import twice
from planning_road_payback import ARCH,FEATURES,configure,menu,policy
from simulator import Action,Game

class RoadPaybackTests(unittest.TestCase):
    def setUp(self):
        g=Game(32);g.phase="main";g.turn=8
        v=EDGES[0][0];g.buildings[v]=(0,1)
        g.transfer(None,0,(1,1,0,0,0))
        self.g=g;self.a=Action("road",(0,))
        self.bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),
                                 score=lambda v,a:0.)

    def test_only_legal_nonroad_alternatives_and_protected_queue(self):
        g=self.g
        g.validate(self.a)
        v=g.view()
        opts=menu(self.bot,v,self.a)
        self.assertEqual([a for a,x in opts],[Action("end")])
        self.assertEqual(len(opts[0][1]),len(FEATURES))
        self.assertEqual(menu(self.bot,v,self.a,True),())
        self.bot.last_certificate=(self.a,)
        self.assertEqual(menu(self.bot,v,self.a),())

    def test_zero_head_equivalent_on_same_position(self):
        conf=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        d={"weights":[0.]*len(FEATURES),"floor":.05}
        a=policy(32,0,conf)
        b=policy(32,0,{**conf,"architecture":ARCH,"road_payback":d})
        self.assertEqual(a.choose(self.g.view()),b.choose(self.g.view()))
        d["weights"][0]=float("inf")
        with self.assertRaises(ValueError):configure(d)

    def test_paid_road_count_not_a_payoff_by_itself(self):
        a=[0,0,.4,2,0,[1,1,0,0,0],2,None]
        b=[0,0,.4,2,0,[0,0,0,0,0],3,None]
        self.assertLess(twice(a,b,0)[0],0)
        b[0]=2
        self.assertGreater(twice(a,b,0)[0],0)

if __name__=="__main__":unittest.main()
