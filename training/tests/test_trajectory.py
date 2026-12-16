import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from planning_trajectory import ScoreHistory,context,policy,read
from planning_winning_offer import policy as base
from run import Simulation
from train_trajectory import build

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class TrajectoryTests(TestCase):
    def test_samples_once_only_on_own_turn(self):
        h=ScoreHistory()
        for t in range(24):
            for phase in ("roll","main","main"):
                v=SimpleNamespace(phase=phase,turn=t,offer=None,seat=0,scores=(2+t//8,3+t//12,2,2))
                h.add(v)
        self.assertEqual([x[0] for x in h.samples],[4,8,12,16,20])
        self.assertEqual(h.samples[-1][1],(4,4,2,2))

    def test_score_history_discriminates_equal_scoreboards(self):
        views=lambda t,s:SimpleNamespace(phase="roll",turn=t,offer=None,seat=0,scores=s)
        a=ScoreHistory();b=ScoreHistory()
        for t,s,q in ((4,(4,5,2,2),(5,2,2,2)),(8,(4,6,2,2),(5,5,2,2)),(12,(5,6,2,2),(5,6,2,2))):
            a.add(views(t,s));b.add(views(t,q))
        v=views(12,(5,6,2,2))
        self.assertEqual(context(v,a,"snapshot"),context(v,b,"snapshot"))
        self.assertGreater(context(v,b,"trajectory")[0],context(v,a,"trajectory")[0])

    def test_no_history_falls_back_to_snapshot(self):
        h=ScoreHistory()
        v=SimpleNamespace(phase="roll",turn=12,offer=None,seat=0,scores=(5,6,2,2))
        self.assertEqual(context(v,h,"snapshot"),context(v,h,"trajectory"))

    def test_invalid_flags(self):
        p=build(C,"trajectory")["trajectory"]
        for k,value in (("scale",True),("mode","unknown"),("road",float("nan"))):
            with self.assertRaises(ValueError):read({**p,k:value})

    def test_disabled_schedule_exact_full_game(self):
        seed=15068100
        x=build(C,"trajectory");x["trajectory"]["scale"]=0
        a=Simulation(seed,[policy(seed*4+s,s,x) for s in range(4)],resource_observers=True)
        b=Simulation(seed,[base(seed*4+s,s,C) for s in range(4)],resource_observers=True)
        for _ in range(20000):
            o,v=a.decision();q,w=b.decision()
            move=o.choose(v)
            self.assertEqual(move,q.choose(w))
            a.advance(move);b.advance(move)
            if a.game.winner is not None:break
        else:self.fail("Exact disabled policy did not finish")
