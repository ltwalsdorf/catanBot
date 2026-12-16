import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from planning_field_velocity import ARCH, WINDOW, PublicPace, policy, pressure
from run import Simulation


class FieldVelocityTest(unittest.TestCase):
    def test_only_recent_paid_point_builds_contribute(self):
        tracker=PublicPace()
        ev=lambda k,*d:SimpleNamespace(kind=k,data=d)
        tracker.update((ev("build",1,"settlement",0,(0,)*5),
                        ev("build",1,"road",0,(1,1,0,0,0)),
                        ev("build",2,"city",0,(0,0,0,2,3)),
                        ev("buy",3)))
        self.assertEqual(tracker.counts(),[0,0,1,0])
        tracker.update([ev("turn",0)]*(WINDOW-1))
        self.assertEqual(tracker.counts(),[0,0,1,0])
        tracker.update([ev("turn",1)])
        self.assertEqual(tracker.counts(),[0,0,0,0])

    def test_control_ignores_recent_builds_and_tied_momentum_raises_pressure(self):
        scores=(5,5,5,5)
        self.assertEqual(pressure(scores,[0,0,0,0],0,False),pressure(scores,[0,3,0,0],0,False))
        self.assertGreater(pressure(scores,[0,3,0,0],0,True),pressure(scores,[0,0,0,0],0,True))

    def test_noop_full_game_matches_champion(self):
        live=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_bytes())
        alt={**live,"architecture":ARCH,"field_velocity":{"profile":"swing","history":True,"scale":0.}}
        seed=25054071
        def simulation(c):
            return Simulation(seed,[policy(seed*4+i,i,c if i==2 else live) for i in range(4)],
                              resource_observers=True)
        a,b=simulation(live),simulation(alt)
        for _ in range(8000):
            if a.game.winner is not None:
                self.assertEqual(a.game.winner,b.game.winner)
                self.assertEqual(a.actions,b.actions)
                break
            xa,va=a.decision();xb,vb=b.decision()
            pa,pb=xa.choose(va),xb.choose(vb)
            self.assertEqual(pa,pb)
            a.advance(pa);b.advance(pb)
        else:self.fail("Unfinished test game")

