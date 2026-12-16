import json
from pathlib import Path
from unittest import TestCase
from board import EDGES, settlement_site_open
from planning_setup_roads import read,future,opportunity,policy
from planning_snake import board_features
from planning_winning_offer import policy as older
from run import Simulation
from simulator import Game,SETUP
from train_setup_roads import build

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class SetupRoadTests(TestCase):
    def test_invalid_profiles(self):
        for bad in (None,dict(mode="forecast",weight=True,floor=.3,margin=0),
                dict(mode="unseen",weight=1,floor=.3,margin=0)):
            with self.assertRaises(ValueError):read(bad)

    def test_legal_projected_scenarios_through_remaining_setup(self):
        for seed in range(14667880,14667885):
            g=Game(seed)
            g.step(g.legal_actions()[9])
            v=g.view();p=board_features(v.board)
            for a in v.actions:
                edge=a.args[0]
                for style in (0,1,2):
                    b,r=future(p,v,edge,style,older(0,0,C).lookahead)
                    self.assertEqual([sum(bool(t and t[0]==s) for t in b) for s in range(4)],[2]*4)
                    self.assertEqual([r.count(s) for s in range(4)],[1,2,2,2])
                    self.assertIsNone(r[edge])
                    for i,site in enumerate(b):
                        if site:
                            altered=b[:i]+(None,)+b[i+1:]
                            self.assertTrue(settlement_site_open(altered,i))
                    for i,owner in enumerate(r):
                        if owner is not None:
                            self.assertTrue(any(b[vtx] and b[vtx][0]==owner for vtx in EDGES[i]))
                    self.assertLessEqual(opportunity(p,b,r,0,edge,True),opportunity(p,b,r,0,edge,False))

    def test_second_arm_exact_first_setup_road(self):
        for seed in range(14,24):
            g=Game(seed)
            g.step(g.legal_actions()[5])
            v=g.view()
            self.assertEqual(policy(seed,0,build(C,"second-only")).choose(v),older(seed,0,C).choose(v))

    def test_disabled_signal_exact_full_match(self):
        seed=14768600
        cfg=build(C,"competition")
        cfg["setup_roads"]["weight"]=0
        a=Simulation(seed,[policy(seed*4+s,s,cfg) for s in range(4)],resource_observers=True)
        b=Simulation(seed,[older(seed*4+s,s,C) for s in range(4)],resource_observers=True)
        for i in range(20000):
            x,v=a.decision();y,w=b.decision()
            m=x.choose(v)
            self.assertEqual(m,y.choose(w))
            a.advance(m);b.advance(m)
            self.assertEqual(a.game.winner,b.game.winner)
            if a.game.winner is not None:break
        else:self.fail("Match unfinished")
