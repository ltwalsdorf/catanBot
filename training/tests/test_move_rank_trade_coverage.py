import unittest
from types import SimpleNamespace
from unittest.mock import patch

import training  # Expose grouped training modules.
from collect_move_rank_trade_coverage import options
from simulator import Action


class TradeCoverageTests(unittest.TestCase):
    def test_outgoing_uses_only_legal_economy(self):
        options_=(Action("bank",(0,1)),Action("end"),Action("offer"))
        view=SimpleNamespace(actions=options_)
        bot=SimpleNamespace(score=lambda v,a:{"bank":2,"end":1}[a.kind])
        self.assertEqual(options(bot,view,Action("offer"),"outgoing"),options_[:1])
        bot.score=lambda v,a:100
        self.assertEqual(options(bot,view,Action("offer"),"outgoing"),())

    @patch("collect_move_rank_trade_coverage.value",lambda h,goals:h[2])
    @patch("collect_move_rank_trade_coverage.projects",lambda v,s:())
    def test_premium_contains_original_payment_and_not_goods(self):
        offer=SimpleNamespace(maker=1,give=(0,1,0,0,0),take=(1,0,0,0,0))
        v=SimpleNamespace(offer=offer,seat=0,actions=(Action("counter"),Action("reject")),
                          hand=(1,0,0,0,0),hand_sizes=(1,3,0,0))
        out=options(None,v,Action("reject"),"incoming")
        self.assertEqual(out,tuple(Action("counter",(1,offer.take,(0,1,n,0,0))) for n in (1,2)))
        v.hand=(0,1,0,0,0)
        self.assertEqual(options(None,v,Action("reject"),"incoming"),())
