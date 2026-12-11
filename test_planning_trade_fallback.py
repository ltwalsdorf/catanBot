from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_trade_fallback import FallbackBot,TradeFallback,read_fallback
from planning_trade_premium import PremiumBot
from simulator import Action,Event,Offer,bundle


def example():
    bot=FallbackBot.__new__(FallbackBot)
    bot.fallback=TradeFallback(1.5,.95,1.,.4)
    bot.fallback_seat=0
    bot.proactive_pending=None
    bot.premium_resistance=[0.]*4
    bot.declined_this_turn=set()
    return bot


def signal(bot,*events):
    with patch.object(PremiumBot,"observe"):
        bot.observe(SimpleNamespace(events=events))


class FallbackTest(unittest.TestCase):
    def test_keeps_counter_and_preserves_original_offer_after_rival_refusal(self):
        b=example()
        give,take,premium=bundle([0]),bundle([1]),bundle([1,1])
        o=Offer(0,1,give,premium)
        given=Action("offer",(1,give,take))
        view=SimpleNamespace()
        with patch("planning_monopoly.MonopolyBot.offers",return_value=[(.4,given)]), \
             patch.object(PremiumBot,"premium_options",return_value=[(.8,premium)]):
            b.premium=SimpleNamespace(opening=1)
            self.assertEqual(list(b.offers(view)),[(.8,Action("offer",(1,give,premium)))])
            signal(b,Event("offer",(o,)),Event("reject",(1,)))
            self.assertEqual(list(b.offers(view)),[(.4,given)])
            self.assertEqual(list(b.premium_options(view,1,0,take)),[(.8,premium)])
            self.assertEqual(list(b.premium_options(view,2,0,take,True)),[(.8,premium)])

    def test_discount_counter_and_subsequent_acceptance_relearns(self):
        b=example()
        o=Offer(0,1,bundle([0]),bundle([1,1]))
        c=Offer(1,0,bundle([1]),bundle([0]))
        signal(b,Event("offer",(o,)),Event("counter",(c,)))
        self.assertEqual(b.premium_resistance[1],.4)
        signal(b,Event("offer",(o,)),Event("accept",(1,)),Event("trade",(o,)))
        self.assertAlmostEqual(b.premium_resistance[1],.14)
        self.assertNotIn(1,b.declined_this_turn)
        signal(b,Event("turn",(3,)))
        self.assertAlmostEqual(b.premium_resistance[1],.133)

    def test_never_use_other_players_trades_or_own_counters_as_proactive_evidence(self):
        b=example()
        o=Offer(2,1,bundle([0]),bundle([1,1]))
        c=Offer(0,1,bundle([0]),bundle([1,1]))
        signal(b,Event("offer",(o,)),Event("reject",(1,)),Event("counter",(c,)),Event("reject",(1,)))
        self.assertEqual(b.premium_resistance,[0.]*4)

    def test_strictly_bounds_checkpoint_values(self):
        with self.assertRaises(ValueError):
            read_fallback({"threshold":2,"decay":1.1,"same_turn":.5,"counter_weight":0})

if __name__=="__main__":unittest.main()
