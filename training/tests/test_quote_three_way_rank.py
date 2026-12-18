from unittest import TestCase
from types import SimpleNamespace
from simulator import Action
import train_quote_three_way_rank as job


class TestQuoteThreeWayRank(TestCase):
    def test_economic_anchor_respects_funded_point(self):
        b=SimpleNamespace(score=lambda v,a: a.kind=="buy")
        v=SimpleNamespace(actions=[Action("offer"),Action("buy"),Action("end")])
        self.assertEqual(job.economic(b,v),Action("buy"))
        v.actions.append(Action("settlement",(1,)))
        self.assertIsNone(job.economic(b,v))

    def test_choice_margin_and_uncertain_payment(self):
        self.assertEqual(job.pick([.01,.05]),0)
        self.assertEqual(job.pick([.06,.05]),1)
        self.assertEqual(job.pick([.06,.07]),2)
        b=SimpleNamespace(beliefs=lambda seat:{(1,0,0,0,0):1.,(0,1,0,0,0):3.})
        self.assertEqual(job.readiness(b,1,(1,0,0,0,0)),.25)
