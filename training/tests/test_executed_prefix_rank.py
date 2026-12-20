import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
import train_executed_prefix_rank as job


class PrefixRankTest(unittest.TestCase):
    def test_no_history_across_an_intervening_action(self):
        moves=[("main",0,Action("bank",(0,1))),("offer",1,Action("reject")),
               ("main",0,Action("road",(4,))),("main",0,Action("end"))]
        class Simulation:
            def __init__(self):
                self.i=0
                self.game=SimpleNamespace(winner=None)
            def decision(self):
                phase,seat,action=moves[self.i]
                return SimpleNamespace(choose=lambda _:action),SimpleNamespace(phase=phase,seat=seat,offer=None)
            def advance(self,action):
                self.i+=1
                if self.i==len(moves):
                    self.game.winner=0
        seen=[]
        def collect(_b,_v,_a,i,res,_found):
            seen.append((i,res))
            return {}
        with patch.object(job.core,"source",side_effect=lambda *_:Simulation()), patch.object(job,"locked",return_value=False), patch.object(job,"vector",side_effect=lambda _,a:a.kind), patch.object(job,"menu",side_effect=collect):
            job.traverse((1,0,0,False))
        self.assertEqual(seen,[(0,None),(2,None),(3,"road")])

    def test_interactive_offer_does_not_become_a_prefix(self):
        m=Action("bank",(0,1))
        self.assertFalse(job.economical(SimpleNamespace(phase="main",offer=object()),m))
        self.assertFalse(job.economical(SimpleNamespace(phase="roll",offer=None),m))
        self.assertTrue(job.economical(SimpleNamespace(phase="main",offer=None),m))

    def test_wrong_turn_or_actor_returns_no_candidate(self):
        prior=dict(turn=1,seat=0)
        self.assertEqual(job.menu(None,SimpleNamespace(turn=2,seat=0),None,1,prior,{}),{})
        self.assertEqual(job.menu(None,SimpleNamespace(turn=1,seat=1),None,1,prior,{}),{})

    def test_gate_requires_genuine_disagreements(self):
        row=dict(history_vs_plain=0,history_vs_placebo=5,history=90,
                 anchor=80,always=78,plain=76,placebo=75,history_first=4,history_second=6)
        self.assertFalse(job.gate({"0":row,"1":row}))
