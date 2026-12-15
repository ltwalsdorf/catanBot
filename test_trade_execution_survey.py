from types import SimpleNamespace
from unittest import TestCase
from simulator import Action, Offer
from survey_trade_execution import effects, eligible, opportunity


class TradeExecutionSurveyTest(TestCase):
    def setUp(self):
        self.offer = Offer(0, 2, (0,1,0,0,0), (2,0,0,0,0))

    def view(self, seat, *kinds):
        return SimpleNamespace(offer=self.offer, seat=seat, phase="main", scores=(4,5,6,7),
                               actions=tuple(map(Action,kinds)))

    def test_exact_menu_and_payer_perspective(self):
        respond = self.view(2, "accept", "reject", "counter")
        confirm = self.view(0, "confirm", "cancel")
        self.assertEqual(opportunity(respond,Action("reject")),("accept","premium_paid","reject"))
        self.assertEqual(opportunity(confirm,Action("confirm")),("confirm","premium_received","cancel"))
        self.assertIsNone(opportunity(respond,Action("counter")))
        self.assertIsNone(opportunity(self.view(2, "reject"),Action("reject")))
        self.assertIsNone(opportunity(self.view(0, "cancel"),Action("cancel")))
        respond.scores = (8,4,4,2)
        self.assertIsNone(opportunity(respond,Action("accept")))

    def test_effect_follows_baseline_direction_and_clusters(self):
        sample={"stage":"accept","price":"premium_paid",
                "tapes":[[1,[1,True,2],[0,False,0]],[2,[1,False,1],[0,False,0]]]}
        data = [{"seed":1,"case":dict(sample,policy="reject")},
                {"seed":1,"case":dict(sample,policy="reject")},
                {"seed":2,"case":dict(sample,policy="accept")}]
        out=effects(data,"accept","premium_paid")
        self.assertEqual(out["positive"]["gain"],1)
        self.assertEqual(out["positive"]["cases"],2)
        self.assertEqual(out["positive"]["boards"],1)
        self.assertEqual(out["positive"]["forced_closes"],2)
        self.assertEqual(out["negative"]["gain"],-1)
        self.assertFalse(eligible(out["positive"]))
