import json
from pathlib import Path
from unittest import TestCase

from planning_market_reserve import ARCH,Market,policy
from simulator import Game,Action,Event,Offer
from train_market_reserve import one_per_turn


class MarketReserveTest(TestCase):
    def test_accept_is_not_premium_income_and_expiration_is_per_turn(self):
        g=Game(41)
        g.phase="main"
        g.transfer(None,0,(1,0,0,0,0))
        g.transfer(None,1,(0,2,0,0,0))
        m=Market(0)
        q=Action("offer",(1,(1,0,0,0,0),(0,2,0,0,0)))
        start=0
        for act in (q,Action("accept")):
            g.step(act);m.observe(g.events[start:]);start=len(g.events)
        self.assertEqual(m.features(g.view(seat=0))[7],0)
        g.step(Action("confirm"));m.observe(g.events[start:])
        self.assertEqual(m.features(g.view(seat=0))[7],.2)
        m.observe([Event("turn",(i%4,)) for i in range(17)])
        self.assertFalse(m.h)

    def test_no_private_event_and_counter_sign_is_beneficiary_relative(self):
        m=Market(1)
        q=Offer(0,1,(1,0,0,0,0),(0,2,0,0,0))
        m.observe([Event("trade",(q,),viewers=(0,1)),Event("counter",(q,))])
        self.assertEqual(len(m.h),1)
        self.assertEqual(m.h[0][4],-1)

    def test_first_menu_labels_only_and_censored_end_not_negative(self):
        q=[dict(rows=[(2,"first",False,1),(2,"later",True,0),(6,"censored",False,None)])]
        self.assertEqual(list(one_per_turn(q)),[("first",1)])

    def test_constructor_preserves_inherited_scoring_weights(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg.update(architecture=ARCH,market_reserve={"weights":[0.]*12,"cut":.32})
        b=policy(6,0,cfg);g=Game(6611)
        self.assertIsInstance(b.weights.production,float)
        self.assertIn(b.choose(g.view()),g.legal_actions())
