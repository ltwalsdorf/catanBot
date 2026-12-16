from unittest import TestCase
from audit_premium_receipts import Census,step,summarize
from simulator import Action
import test_counter_execution_survey as old_fixture

class TestPremiumReceipts(TestCase):
    def paid_twin(self,confirm):
        s,original,a=old_fixture.CounterExecutionSurveyTest().state(active_confirm=confirm)
        g=s.game
        c=Census(1)
        step(s,c,a,g.view())
        step(s,c,Action("accept"),g.view())
        self.assertEqual(g.actor,0)
        self.assertEqual(len(c.receipts),0)
        step(s,c,Action(confirm),g.view())
        return c

    def test_beneficiary_not_confirmer(self):
        c=self.paid_twin("confirm")
        self.assertEqual(c.quotes[0]["terminal"],"confirmed")
        r=c.receipts[0]
        self.assertEqual((r["beneficiary"],r["confirmer"],r["source"],r["net"]),(1,0,"counter",1))
        self.assertTrue(r["off_turn"])
        self.assertEqual(c.counts["off_turn_positive_transfers"],1)
        d=summarize([dict(seed=901,seat=1,**c.complete())])
        self.assertEqual(d["games_with_focal_off_turn_premium_counter_receipt"],1)

    def test_canceled_real_twin_has_no_receipt(self):
        c=self.paid_twin("cancel")
        self.assertEqual(c.quotes[0]["response"],"accepted")
        self.assertEqual(c.quotes[0]["terminal"],"canceled")
        self.assertEqual(c.receipts,[])

    def test_unavailable_terms_record_reject_without_confirmation(self):
        s,_,_=old_fixture.CounterExecutionSurveyTest().state()
        g=s.game
        c=Census(1)
        a=Action("counter",(0,(0,1,0,0,0),(3,0,0,0,0)))
        step(s,c,a,g.view())
        self.assertNotIn(Action("accept"),g.legal_actions())
        step(s,c,Action("reject"),g.view())
        self.assertEqual(c.quotes[0]["response"],"unaffordable_reject")
        self.assertEqual(c.receipts,[])

    def test_focal_broadcast_gets_distinct_recipient_segments(self):
        from run import Simulation
        s=Simulation(903,[None]*4)
        g=s.game;g.phase="main"
        g.transfer(None,0,(0,1,0,0,0))
        g.transfer(None,2,(2,0,0,0,0))
        c=Census(0)
        step(s,c,Action("offer",(None,(0,1,0,0,0),(2,0,0,0,0))),g.view())
        self.assertEqual(g.actor,1)
        step(s,c,Action("reject"),g.view())
        self.assertEqual(g.actor,2)
        step(s,c,Action("accept"),g.view())
        step(s,c,Action("confirm"),g.view())
        self.assertEqual([(q["target"],q["terminal"]) for q in c.quotes],[(1,"rejected"),(2,"confirmed")])
        self.assertEqual(c.receipts[0]["source"],"offer")
        self.assertFalse(c.receipts[0]["off_turn"])

    def test_counterparty_group_uses_paired_opponent_order(self):
        from audit_premium_receipts import by_counterparty
        from validate_strong import ORDERS
        c=self.paid_twin("confirm")
        row=dict(seed=901,seat=1,order=4,**c.complete())
        group=by_counterparty([row])
        self.assertEqual(group[ORDERS[4][0]]["2"]["confirmed"],1)
        self.assertEqual(group[ORDERS[4][0]]["2"]["unable"],0)
