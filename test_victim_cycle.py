import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from board import TILES
from fit_victim_cycle import targets
from planning_victim_cycle import ARCH,FEATURES,configure,menu,policy
from simulator import Action,Game,bundle

class VictimCycleTests(unittest.TestCase):
    def setUp(self):
        self.g=Game(25)
        g=self.g
        g.phase="robber"
        g.resume_phase="main"
        self.t=next(i for i in range(len(TILES)) if i!=g.robber)
        for p,v in zip((1,2),TILES[self.t]):
            g.buildings[v]=(p,1)
            g.transfer(None,p,bundle([p]))
        self.bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),
            _expected=lambda q:(1,1,1,1,1),beliefs=lambda q:{(0,1,1,1,0):1.},
            score=lambda view,move:0)
        self.a=Action("robber",(self.t,1))

    def test_only_same_hex_victim_and_without_hidden_input(self):
        g=self.g
        for a in (self.a,Action("robber",(self.t,2))):g.validate(a)
        prev=menu(self.bot,g.view(),self.a)
        self.assertEqual([a.args for a,x in prev],[(self.t,2)])
        self.assertEqual(len(prev[0][1]),len(FEATURES))
        g.transfer(1,None,bundle([1]));g.transfer(None,1,bundle([0]))
        # Private card identity changes; the observation and inferred posterior
        # are the same. No true rival hand is accepted by the feature function.
        self.assertEqual(menu(self.bot,g.view(),self.a),prev)
        self.assertEqual(menu(self.bot,g.view(),self.a,True),())
        self.bot.last_certificate=(self.a,)
        self.assertEqual(menu(self.bot,g.view(),self.a),())

    def test_zero_head_and_bad_weights(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        p={"weights":[0.]*len(FEATURES),"floor":.08}
        a=policy(25,0,cfg);b=policy(25,0,{**cfg,"architecture":ARCH,"victim_cycle":p})
        self.assertEqual(a.choose(self.g.view()),b.choose(self.g.view()))
        p["weights"][0]=float("nan")
        with self.assertRaises(ValueError):configure(p)

    def test_realized_leader_build_costs_more_than_trailer(self):
        z=[[0,0,0] for _ in range(4)]
        z[1][0]=1
        a=targets([7,8,5,4],0,[1,z,None])
        z[1][0]=0;z[2][0]=1
        b=targets([7,8,5,4],0,[1,z,None])
        self.assertLess(a[0],b[0])
        self.assertEqual(a[1],b[1])

if __name__=="__main__":unittest.main()
