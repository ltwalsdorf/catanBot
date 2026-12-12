import unittest
from types import SimpleNamespace
from unittest.mock import patch

from planning_trade_recovery import RecoveryBot,Recovery,read_recovery
from planning_winning_offer import WinningOfferBot
from simulator import Action,Event,Offer,bundle


class RecoveryTests(unittest.TestCase):
    def test_public_reply_only_and_certified_refusal_not_retried(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None), patch.object(WinningOfferBot,"observe"):
            bot=RecoveryBot(offer=(3,.12),recovery=Recovery(.3,1.,3.,.4,1,1))
            g,t=bundle([0]),bundle([1,1])
            protected=Offer(0,1,g,t)
            bot.protected_quote=(1,g,t)
            bot.observe(SimpleNamespace(seat=0,events=[Event("offer",(protected,)),Event("reject",(1,))]))
            self.assertIsNone(bot.failed_quote)
            self.assertEqual(bot.reply_book[1][1],[1.,0.])
            ordinary=Offer(0,2,g,t)
            bot.observe(SimpleNamespace(seat=0,events=[Event("offer",(ordinary,)),Event("reject",(2,))]))
            self.assertEqual(bot.failed_quote,ordinary)
            bot.observe(SimpleNamespace(seat=0,events=[Event("turn",(1,)),Event("offer",(Offer(1,2,g,t),)),Event("accept",(2,))]))
            self.assertIsNone(bot.failed_quote)
            self.assertEqual(bot.reply_book[2][1],[.96,0.])

    def test_once_only_and_does_not_replace_actions_other_than_end(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None), patch.object(WinningOfferBot,"choose") as choose:
            bot=RecoveryBot(offer=(3,.12),recovery=Recovery(.3,1.,3.,.4,1,1))
            bot.last_certificate=bot.last_winning_quote=()
            bot.last_offer=4
            bot.failed_quote=Offer(0,1,bundle([0]),bundle([1]))
            v=SimpleNamespace(seat=0,turn=4,offer=None,actions=(Action("end"),Action("offer"),Action("bank",(0,1))))
            bank=v.actions[-1]
            bot.alternatives=lambda _: [(2.,bank,"bank-build",1.,2.)]
            choose.return_value=Action("roll")
            self.assertEqual(bot.choose(v),Action("roll"))
            choose.return_value=Action("end")
            self.assertEqual(bot.choose(v),bank)
            self.assertEqual(bot.choose(v),Action("end"))

    def test_settings_validate_binary_flags(self):
        with self.assertRaises(ValueError):
            read_recovery(vars(Recovery(.3,1.,3.,.4,.5,1)))
