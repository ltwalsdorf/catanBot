import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from board import EDGES
from planning_trade_roll_recipient import ARCH,grant,measures,payouts,pick,policy
from simulator import Action,Game,ZERO


class RecipientRollTest(TestCase):
    def test_roll_can_already_fund_both_hands_and_remove_trade_credit(self):
        before=(0,0,0,1,3);after=(0,0,0,2,3)
        self.assertEqual(grant(before,after,("city",),((ZERO,1),)),1.)
        self.assertEqual(grant(before,after,("city",),((ZERO,1),((0,0,0,1,0),2))),1/3)

    def test_nonpayable_world_has_no_risk_mass(self):
        g=Game(5212)
        g.phase="main"
        g.buildings[EDGES[0][0]]=(1,1)
        b=SimpleNamespace(beliefs=lambda _:{(1,0,0,1,3):.3,(0,0,0,1,3):.7})
        p,s,f=measures(b,g.view(),1,(0,0,0,1,0),(1,0,0,0,0))
        self.assertAlmostEqual(p,.3)
        self.assertAlmostEqual(s,.3)
        self.assertLessEqual(f,.3+1e-10)

    def test_payout_mass_matches_number_of_ordered_rolls(self):
        g=Game(4112)
        g.buildings[EDGES[0][0]]=(1,1)
        for n in (1,2,3):
            d=payouts(g.board,tuple(g.buildings),tuple(g.bank),g.robber,1,n)
            self.assertEqual(sum(w for _,w in d),36**n)

    def test_same_price_redirect_works_through_real_confirmation(self):
        g=Game(5214)
        g.phase="main"
        give=(0,1,0,0,0);take=(1,0,0,0,0)
        a=Action("offer",(1,give,take))
        info=(1,(1.,.8,.8),((2,(1.,.8,.1)),))
        self.assertEqual(pick(g.view(),a,info,1,.16),a)
        b=pick(g.view(),a,info,2,.16)
        self.assertEqual(b,Action("offer",(2,give,take)))
        g.transfer(None,0,give);g.transfer(None,2,take)
        g.step(b);g.step(Action("accept"));g.step(Action("confirm"))
        self.assertEqual(tuple(g.players[0].cards),take)
        self.assertEqual(tuple(g.players[2].cards),give)
        g.check_invariants()

    def test_constructed_policy_does_not_override_inherited_weights(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg.update(architecture=ARCH,recipient_roll=dict(mode=2,floor=.06))
        b=policy(451,0,cfg);g=Game(61)
        self.assertIsInstance(b.weights.production,float)
        self.assertIn(b.choose(g.view()),g.legal_actions())
