import json
from pathlib import Path
from unittest import TestCase
from board import settlement_site_open
from fit_claim_bank import value
from planning_claim_bank import ARCH,FEATURES,policy,read,relative_targets
from planning_winning_offer import policy as base
from run import Simulation
from simulator import Game

CONTROL=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class ClaimBankTests(TestCase):
    def test_config_and_noop(self):
        invalid={"weights":[0.]*len(FEATURES),"floor":True}
        with self.assertRaises(ValueError):read(invalid)
        seed=14868100
        c={**CONTROL,"architecture":ARCH,"claim_bank":{"weights":[0.]*len(FEATURES),"floor":0}}
        a=Simulation(seed,[policy(seed*4+j,j,c) for j in range(4)],resource_observers=True)
        b=Simulation(seed,[base(seed*4+j,j,CONTROL) for j in range(4)],resource_observers=True)
        for _ in range(18000):
            p,v=a.decision();q,w=b.decision()
            x=p.choose(v)
            self.assertEqual(x,q.choose(w))
            a.advance(x);b.advance(x)
            if a.game.winner is not None:break
        else:self.fail("No-op test game did not finish")

    def test_targets_require_a_legal_site_and_distinct_rival(self):
        g=Game(14868231)
        while g.phase.startswith("setup"):
            g.step(g.legal_actions()[len(g.legal_actions())//3])
        b,r=tuple(g.buildings),tuple(g.roads)
        n=0
        for p in range(4):
            for site,edges,threats in relative_targets(b,r,p):
                self.assertTrue(settlement_site_open(b,site))
                self.assertIn(edges,(0,1))
                self.assertTrue(all(s!=p and d in (0,1) for d,s,_ in threats))
                n+=1
        self.assertGreater(n,0)

    def test_target_claim_and_alternate_settlement_are_not_conflated(self):
        direct=value([[5,0,24,"claim"],4,[],[],1,None],0)
        rival=value([[5,1,24,"claim"],4,[[5,0,31]],[],1,None],0)
        self.assertEqual(tuple(direct[1:5]),(1,0,1,1))
        self.assertEqual(tuple(rival[1:5]),(0,1,1,1))
        self.assertGreater(direct[0],rival[0])
