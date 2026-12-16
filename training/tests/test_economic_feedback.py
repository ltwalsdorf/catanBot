import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_economic_feedback import ARCH,KEYS,choose_role,configure,policy
from planning_winning_offer import WinningOfferBot
from run import Simulation
from simulator import Action,Event

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"

class EconomicFeedbackTests(TestCase):
    def setUp(self):
        self.cfg=json.loads(MODEL.read_text())

    def model(self,seed,seat,vals):
        return policy(seed,seat,{**self.cfg,"architecture":ARCH,"economic_feedback":dict(zip(KEYS,vals))})

    def test_feedback_uses_completed_cycles_and_own_point_builds(self):
        b=self.model(4,1,(1.,1.,2,.05,True,"both"))
        with patch.object(WinningOfferBot,"observe"):
            b.observe(SimpleNamespace(events=(Event("gain",(0,(2,0,0,0,0))),
                                               Event("gain",(1,(0,0,1,0,0))),
                                               Event("turn",(1,)))))
            self.assertEqual(b.window,((2,1,0,0),))
            self.assertEqual(b.income,[0]*4)
            b.observe(SimpleNamespace(events=(Event("build",(1,"city",0,(0,0,0,2,3))),)))
            self.assertEqual(b.last_build,1)

    def test_feedback_recovery_depends_on_realized_relative_receipts(self):
        v=SimpleNamespace(seat=0,scores=(4,7,6,5),development_remaining=12)
        s=(1.,-.66,.8,.12,.03,.10,.5,True,{"city":3,"settlement":3,"buy":2},.74)
        with patch("planning_economic_feedback.signals",return_value=s):
            self.assertEqual(choose_role(v,(),0,"base",(1.,1.4,2,.06,True,"both")),"recover")
            self.assertEqual(choose_role(v,(),0,"base",(1.,0.,2,.06,True,"no_feedback")),"base")

    def test_zero_feedback_preserves_action_sequence(self):
        seed=23
        a=Simulation(seed,[policy(seed*4+p,p,self.cfg) for p in range(4)],resource_observers=True)
        b=Simulation(seed,[self.model(seed*4+p,p,(0.,1.,2,.06,True,"both")) for p in range(4)],resource_observers=True)
        for _ in range(2400):
            if a.game.winner is not None:break
            x,v=a.decision();y,w=b.decision()
            move=x.choose(v)
            self.assertEqual(move,y.choose(w))
            a.advance(move);b.advance(move)
        self.assertIsNotNone(a.game.winner)
        self.assertEqual(a.game.winner,b.game.winner)
        self.assertGreater(sum(x.shadow_calls for x in b.bots),0)

    def test_invalid_configuration(self):
        d=dict(zip(KEYS,(1.,1.,2,.04,True,"both")))
        self.assertEqual(configure(d),tuple(d.values()))
        for x in ({**d,"stickiness":4},{**d,"trade_feedback":1},{**d,"response":float("nan")}):
            with self.assertRaises(ValueError):configure(x)
