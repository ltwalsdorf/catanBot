from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from run import Simulation
from simulator import Action, Offer
from survey_counter_execution import eligible,advance_negotiation,report


class CounterExecutionSurveyTest(TestCase):
    def state(self,maker_answer="accept",active_confirm="confirm"):
        bots=[SimpleNamespace(choose=lambda v:Action(active_confirm) if Action("confirm") in v.actions else Action(maker_answer)),
              SimpleNamespace(choose=lambda v:Action("reject")),None,None]
        s=Simulation(901,bots)
        g=s.game
        g.phase="main"
        original=Offer(0,1,(1,0,0,0,0),(0,1,0,0,0))
        g.transfer(None,0,(2,0,0,0,0));g.transfer(None,1,(0,1,0,0,0))
        s.advance(Action("offer",(original.target,original.give,original.take)))
        counter=Action("counter",(0,original.take,(2,0,0,0,0)))
        return s,original,counter

    def test_real_counter_is_not_closed_on_acceptance_alone(self):
        for confirm in ("confirm","cancel"):
            s,o,a=self.state(active_confirm=confirm)
            self.assertTrue(eligible(s.game.view(),a))
            self.assertFalse(eligible(replace(s.game.view(),scores=(8,0,0,0)),a))
            q=Offer(1,*a.args)
            after=advance_negotiation(s,a,q,1)
            self.assertEqual(after,dict(accepted=True,closed=(confirm=="confirm"),
                                        net_cards=int(confirm=="confirm")))
            self.assertEqual(sum(s.game.players[1].cards),1+int(confirm=="confirm"))
            self.assertIsNone(s.game.offer)

    def test_original_accept_and_reject_are_distinct(self):
        s,o,_=self.state("confirm")
        self.assertEqual(advance_negotiation(s,Action("accept"),o,1),
                         dict(accepted=True,closed=True,net_cards=0))
        s,o,_=self.state("confirm")
        self.assertEqual(advance_negotiation(s,Action("reject"),o,1),
                         dict(accepted=False,closed=False,net_cards=0))

    def test_counts_premium_only_when_closed_and_clusters_by_board(self):
        vals={"counter":dict(accepted=True,closed=False,net_cards=0,won=0),
              "accept":dict(accepted=True,closed=True,net_cards=0,won=1),
              "reject":dict(accepted=False,closed=False,net_cards=0,won=0)}
        row={"seed":3,"strict":False,"exposure":{"even":1},
             "case":{"cohort":"even","tapes":[[1,vals],[2,vals]]}}
        out=report([row,row])["mixed:even"]
        self.assertEqual(out["cases"],2)
        self.assertEqual(out["paired"]["accept:counter"]["boards"],1)
        self.assertEqual(out["paired"]["accept:counter"]["gain"],1)
        self.assertEqual(out["arms"]["counter"]["accepted"],4)
        self.assertEqual(out["arms"]["counter"]["closed"],0)
