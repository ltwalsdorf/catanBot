import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from dataclasses import replace
from board import EDGES
from fit_road_patience import utility
from planning_road_patience import ARCH,FEATURES,configure,context,policy,simple
from simulator import Action,Game

class RoadPatienceTests(unittest.TestCase):
    def setUp(self):
        g=Game(32);g.phase="main";g.turn=8
        g.buildings[EDGES[0][0]]=(0,1)
        g.transfer(None,0,(1,1,0,0,0))
        self.g=g
        self.a=Action("road",(0,))
        self.bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),score=lambda v,a:0.)

    def test_context_protects_road_award_and_forced_lines(self):
        v=self.g.view()
        self.g.validate(self.a)
        self.assertEqual(len(context(self.bot,v,self.a)),len(FEATURES))
        self.assertEqual(context(self.bot,replace(v,road_award=0),self.a),())
        self.assertEqual(context(self.bot,v,self.a,True),())
        self.assertEqual(context(self.bot,replace(v,scores=(2,9,3,3)),self.a),())

    def test_end_only_rule_dislikes_discard_and_contest(self):
        baseline=(.1,.3,.3,.4,0.,0.,0.,.2,0.,0.)
        risky=(.1,.3,.3,.4,.3,1.,0.,.2,0.,0.)
        for k in ("reserve","city","route"):
            self.assertLess(simple(risky,k),simple(baseline,k))

    def test_noop_is_exact_and_reward_counts_first_build(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        a=policy(32,0,cfg)
        b=policy(32,0,{**cfg,"architecture":ARCH,"road_patience":{"kind":"reserve","floor":2.0}})
        self.assertEqual(a.choose(self.g.view()),b.choose(self.g.view()))
        self.assertEqual(utility((0,.2,4,"road",None),(1,.3,2,"city",None),0)[2],1.)
        with self.assertRaises(ValueError):configure({"kind":"reserve","floor":float("nan")})

if __name__=="__main__":unittest.main()
