import json
from pathlib import Path
from unittest import TestCase
from planning_second_pick import ARCH,DIMENSIONS,options,policy,read
from planning_winning_offer import policy as baseline
from run import Simulation

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class SecondPickTests(TestCase):
    def test_only_second_placement_and_legal_candidates(self):
        count=0
        for seed in range(15267800,15267804):
            s=Simulation(seed,[baseline(seed*4+i,i,C) for i in range(4)],resource_observers=True)
            while s.game.phase.startswith("setup"):
                bot,v=s.decision();a=bot.choose(v)
                r=options(bot,v,a)
                if not (v.phase=="setup_settlement" and s.game.setup>=4):
                    self.assertEqual(r,())
                for y,x in r:
                    self.assertNotEqual(a,y)
                    self.assertIn(y,v.actions)
                    self.assertEqual(len(x),len(DIMENSIONS))
                    self.assertLessEqual(x[0],.00045)
                    s.game.validate(y)
                count+=len(r)
                s.advance(a)
        self.assertGreater(count,20)

    def test_bad_heads_rejected(self):
        for invalid in (None,{"weights":[0.]*len(DIMENSIONS),"floor":True},{"weights":[],"floor":.1}):
            with self.assertRaises(ValueError):read(invalid)

    def test_disabled_head_exact_entire_game(self):
        seed=15268111
        cfg={**C,"architecture":ARCH,"second_pick":{"weights":[0.]*len(DIMENSIONS),"floor":0}}
        a=Simulation(seed,[policy(seed*4+s,s,cfg) for s in range(4)],resource_observers=True)
        b=Simulation(seed,[baseline(seed*4+s,s,C) for s in range(4)],resource_observers=True)
        for _ in range(20000):
            x,v=a.decision();y,w=b.decision()
            step=x.choose(v)
            self.assertEqual(step,y.choose(w))
            a.advance(step);b.advance(step)
            if a.game.winner is not None:break
        else:self.fail("Test game unfinished")
