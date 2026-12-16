import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from planning_trade_threat import Threat,TradeThreatBot,can_finish,concern
from planning_winning_offer import WinningOfferBot
from simulator import Action,COSTS,Game,Offer,bundle


class TradeThreatTests(unittest.TestCase):
    def test_known_cards_needed_for_actual_city_finish(self):
        game=Game(61)
        game.buildings[0]=(1,1)
        v=game.view()
        h=COSTS["city"]
        x=(v.board,v.buildings,v.roads,v.bank,1)
        self.assertTrue(can_finish(*x,9,None,h,1))
        self.assertFalse(can_finish(*x,9,None,bundle([0,3,4]),1))
        self.assertFalse(can_finish(*x,8,None,h,1))

    def test_only_new_likely_win_is_penalized(self):
        game=Game(61)
        game.buildings[0]=(1,1)
        v=replace(game.view(),phase="main",hand=bundle([4]),scores=(6,9,0,0))
        a=Action("offer",(1,bundle([4]),bundle([0])))
        hand=bundle([0,3,3,4,4])
        bot=SimpleNamespace(trade_threat=Threat(.12,.1,8,1,3),beliefs=lambda _: {hand:.8})
        self.assertGreater(concern(bot,v,a)[0],.12)
        bot.beliefs=lambda _: {bundle([0,3,3,4,4,4]):.8}
        self.assertLess(concern(bot,v,a)[0],.12)

    def test_protected_offer_does_not_consult_trade_veto(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None), patch.object(WinningOfferBot,"choose") as p, patch("planning_trade_threat.concern") as risk:
            bot=TradeThreatBot(offer=(3,.12),threat=Threat(.12,.1,8,1,3))
            bot.last_offer=-1; bot.cert_queue=(); bot.last_certificate=(); bot.last_winning_quote=("proof",)
            a=Action("offer",(1,bundle([4]),bundle([0])))
            p.return_value=a
            self.assertEqual(bot.choose(SimpleNamespace(phase="main")),a)
            risk.assert_not_called()
