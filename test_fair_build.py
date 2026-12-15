from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from board import EDGES
from planning_fair_build import ACCEPT,FairBuildBot,context,risk,position
from simulator import Action,Game


class FairBuildTest(TestCase):
    def trade(self):
        g=Game(724)
        g.phase="main"
        g.buildings[EDGES[0][0]]=(1,1)
        g.transfer(None,1,(1,0,0,1,3))
        g.transfer(None,0,(0,0,0,1,0))
        g.step(Action("offer",(1,(0,0,0,1,0),(1,0,0,0,0))))
        return g

    def test_off_turn_accept_can_exactly_fund_and_paid_city(self):
        g=self.trade()
        v=g.view()
        self.assertEqual(context(v,Action("reject")),("city",))
        g.step(ACCEPT)
        self.assertEqual(g.actor,0)
        g.step(Action("confirm"))
        self.assertEqual(g.players[1].cards,[0,0,0,2,3])
        g.step(Action("end"))
        g.dice=iter([10])
        g.step(Action("roll"))
        action=next(a for a in g.legal_actions() if a.kind=="city")
        g.step(action)
        self.assertEqual(g.buildings[EDGES[0][0]],(1,2))
        g.check_invariants()

    def test_no_override_for_proof_late_score_or_missing_legal_reply(self):
        v=self.trade().view()
        for x in (replace(v,scores=(8,2,0,0)),replace(v,actions=(Action("reject"),))):
            self.assertIsNone(context(x,Action("reject")))
        self.assertIsNone(context(v,Action("reject"),True))
        self.assertIsNone(context(v,ACCEPT))

    def test_risk_conditions_on_payment_and_counts_only_new_legal_recipe(self):
        v=self.trade().view()
        # First world cannot pay the incoming offered wheat. The second
        # newly pays for a settlement, the third gains no new recipe.
        beliefs={(0,1,1,0,0):.6,(0,1,1,2,0):.1,(0,0,1,2,0):.3}
        with patch("planning_fair_build.position",return_value=("settlement",)):
            self.assertAlmostEqual(risk(SimpleNamespace(beliefs=lambda _:beliefs),v),.25)
            self.assertIsNone(risk(SimpleNamespace(beliefs=lambda _:{(0,1,1,0,0):1}),v))

    def test_no_virtual_settlement_or_extra_city_pieces(self):
        g=self.trade()
        self.assertEqual(position(tuple(g.buildings),tuple(g.roads),1),("city",))
        self.assertEqual(position(tuple(g.buildings),tuple(g.roads),0),())

    def test_substituting_for_an_already_funded_recipe_is_not_broadening(self):
        g=self.trade()
        v=replace(g.view(),hand=(1,1,1,1,3))
        with patch("planning_fair_build.position",return_value=("city","settlement")):
            self.assertIsNone(context(v,Action("reject")))


    def test_policy_veto_is_only_the_rival_feature(self):
        v=self.trade().view()
        reject=Action("reject")
        b=FairBuildBot.__new__(FairBuildBot)
        b.cap=.25
        b.cert_queue=[]
        b.last_certificate=()
        b.last_winning_quote=()
        with patch("planning_winning_offer.WinningOfferBot.choose",return_value=reject):
            with patch("planning_fair_build.risk",return_value=.2):
                self.assertEqual(b.choose(v),ACCEPT)
            with patch("planning_fair_build.risk",return_value=.3):
                self.assertEqual(b.choose(v),reject)
                b.cap=1
                self.assertEqual(b.choose(v),ACCEPT)
