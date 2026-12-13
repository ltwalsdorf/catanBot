from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_trade_retry import RetryBot,TradeRetry,read_retry
from planning_trade_premium import PremiumBot
from simulator import Action,Event,Offer,bundle


def make():
    bot=RetryBot.__new__(RetryBot)
    bot.retry_seat=0
    bot.retry_config=TradeRetry(.15,1,.05)
    bot.original_quote=bot.failed_quote=None
    bot.retry_context=False
    bot.last_offer=9
    return bot


def observe(bot,*events):
    with patch.object(PremiumBot,"observe"):
        bot.observe(SimpleNamespace(events=events))


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.give=bundle([0])
        self.premium=Offer(0,1,self.give,bundle([2,2]))
        self.balanced=Action("offer",(1,self.give,bundle([2])))
        self.view=SimpleNamespace(turn=9,phase="main",offer=None,actions=(Action("offer"),Action("end")))

    def test_rejected_own_quote_allows_one_legal_economic_retry(self):
        b=make()
        observe(b,Event("offer",(self.premium,)),Event("reject",(1,)))
        def choose(bot,view):
            if bot.last_offer==view.turn:
                return Action("end")
            r=list(bot.offers(view))
            self.assertEqual(r,[(.55,self.balanced)])
            return r[0][1]
        lower=Action("offer",(1,self.give,bundle([3])))
        else_target=Action("offer",(2,self.give,bundle([2])))
        else_payment=Action("offer",(1,bundle([4]),bundle([2])))
        with patch.object(PremiumBot,"choose",choose), patch("planning_monopoly.MonopolyBot.offers",
            return_value=[(.5,self.balanced),(.1,lower),(3,else_target),(3,else_payment)]):
            self.assertEqual(b.choose(self.view),self.balanced)
            self.assertEqual(b.last_offer,9)
            self.assertIsNone(b.failed_quote)
            self.assertEqual(b.choose(self.view).kind,"end")

    def test_prefer_normal_action_when_better_without_unlocking_other_offers(self):
        b=make()
        observe(b,Event("offer",(self.premium,)),Event("reject",(1,)))
        with patch.object(PremiumBot,"choose",return_value=Action("bank",(0,2))):
            self.assertEqual(b.choose(self.view).kind,"bank")
        self.assertEqual(b.last_offer,9)
        self.assertIsNotNone(b.failed_quote)
        observe(b,Event("turn",(1,)))
        self.assertIsNone(b.failed_quote)

    def test_no_retry_for_countered_accepted_balanced_or_foreign_offers(self):
        for o,k,d in [(self.premium,"accept",1),(self.premium,"counter",self.premium),
                      (Offer(0,1,self.give,bundle([2])),"reject",1),
                      (Offer(2,1,self.give,bundle([2,3])),"reject",1)]:
            with self.subTest(o=o,k=k):
                b=make()
                observe(b,Event("offer",(o,)),Event(k,(d,)))
                self.assertIsNone(b.failed_quote)
        b=make()
        observe(b,Event("counter",(self.premium,)),Event("reject",(1,)))
        self.assertIsNone(b.failed_quote)

    def test_config_loader_rejects_invalid_coefficients(self):
        with self.assertRaises(ValueError):
            read_retry({"minimum":float("nan"),"scale":1,"original_bonus":0})

if __name__=="__main__":unittest.main()
