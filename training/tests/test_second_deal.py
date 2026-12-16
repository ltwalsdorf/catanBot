import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_second_deal import ARCH,KEYS,admissible,configure,policy
from planning_winning_offer import WinningOfferBot
from simulator import Action,Event,Offer

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"
WOOD=(1,0,0,0,0)
BRICK=(0,1,0,0,0)
ORE=(0,0,0,0,1)

class SecondDealTests(TestCase):
    def setUp(self):
        cfg=json.loads(MODEL.read_text())
        self.b=policy(9,0,{**cfg,"architecture":ARCH,"second_deal":dict(zip(KEYS,(.1,.08,2,False,False,False)))})
        self.b.last_certificate=()
        self.b.last_winning_quote=()
        self.b.last_offer=8
        self.v=SimpleNamespace(turn=8,seat=0,phase="main",offer=None,scores=(5,4,4,4),actions=(Action("end"),Action("offer")))
        self.a=Action("offer",(2,BRICK,ORE))

    def observe(self,*events):
        with patch.object(WinningOfferBot,"observe",return_value=None):
            self.b.observe(SimpleNamespace(events=events))

    def test_only_after_own_confirmed_deal_and_never_reopen(self):
        trade=Event("trade",(Offer(0,1,WOOD,BRICK),))
        with patch.object(WinningOfferBot,"choose",return_value=Action("end")), patch(
                "planning_second_deal.concrete",return_value=(self.a,("city",),.45,.05,1.)):
            self.observe(Event("turn",(1,)),trade)
            self.assertEqual(self.b.choose(self.v).kind,"end")
            self.observe(Event("turn",(0,)),Event("reject",(1,)))
            self.assertEqual(self.b.choose(self.v).kind,"end")
            self.observe(trade)
            self.assertEqual(self.b.choose(self.v),self.a)
            self.observe(Event("reject",(2,)))
            self.assertEqual(self.b.choose(self.v).kind,"end")
            self.assertTrue(self.b.attempted)
            self.assertEqual(self.b.rejected,1)

    def test_detect_reverse_quote_but_not_new_counterpart(self):
        first=(1,WOOD,BRICK)
        self.assertFalse(admissible(Action("offer",(1,BRICK,WOOD)),first))
        self.assertTrue(admissible(Action("offer",(2,BRICK,WOOD)),first))

    def test_validates_configuration(self):
        w=dict(zip(KEYS,(.13,.11,1,False,False,False)))
        self.assertEqual(configure(w),tuple(w.values()))
        with self.assertRaises(ValueError):configure({**w,"max_pay":3})
        with self.assertRaises(ValueError):configure({**w,"monitor":1})

    def test_monitor_does_not_change_incumbent_action_sequence(self):
        from run import Simulation
        cfg=json.loads(MODEL.read_text())
        probe={**cfg,"architecture":ARCH,
               "second_deal":dict(zip(KEYS,(.08,.055,2,True,False,True)))}
        checks=0
        for seed in (18,29,49):
            a=Simulation(seed,[policy(seed*4+p,p,cfg) for p in range(4)],resource_observers=True)
            b=Simulation(seed,[policy(seed*4+p,p,probe) for p in range(4)],resource_observers=True)
            for _ in range(2400):
                if a.game.winner is not None:break
                x,v=a.decision();y,w=b.decision()
                move=x.choose(v)
                self.assertEqual(move,y.choose(w))
                a.advance(move);b.advance(move)
            self.assertIsNotNone(a.game.winner)
            self.assertEqual(a.game.winner,b.game.winner)
            checks+=sum(x.second_end_checks for x in b.bots)
        self.assertGreater(checks,0)
