from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_trade_adaptive import AdaptiveTradeBot, TradeAdaptive, read_adaptive
from planning_trade_premium import PremiumBot
from simulator import Action, Event, Offer, bundle
from train_trade_adaptive import Conservative


class TradeHistoryTest(unittest.TestCase):
    def test_observed_price_by_responder_and_exact_counts(self):
        bot=AdaptiveTradeBot.__new__(AdaptiveTradeBot)
        bot.live_offer=None
        bot.responses_seen={}
        bot.observed_demand={}
        o=Offer(0,1,bundle([1]),bundle([3,3]))
        counter=Offer(1,0,bundle([3]),bundle([1,1,2]))
        with patch.object(PremiumBot,"observe"):
            bot.observe(SimpleNamespace(events=(
                Event("offer",(o,)),Event("counter",(counter,)),
                Event("accept",(0,)),Event("trade",(counter,)),
            )))
        self.assertEqual(bot.responses_seen,{(1,2):(0.,1.),(0,3):(1.,0.)})
        self.assertIsNone(bot.live_offer)

    def test_past_response_changes_price_only_for_that_seat(self):
        b=AdaptiveTradeBot.__new__(AdaptiveTradeBot)
        b.adaptive=TradeAdaptive(4,0,0,0)
        b.responses_seen={(0,3):(0,4)}
        b.observed_demand={}
        take2,take3=bundle([1,2]),bundle([1,2,2])
        with patch.object(PremiumBot,"premium_options",return_value=[(.71,take3),(.66,take2)]):
            self.assertEqual(max(b.premium_options(None,0,0,None))[1],take2)
            self.assertEqual(max(b.premium_options(None,2,0,None))[1],take3)

    def test_zero_adjustments_match_parent_scoring(self):
        b=AdaptiveTradeBot.__new__(AdaptiveTradeBot)
        b.adaptive=TradeAdaptive(0,0,0,0)
        b.responses_seen={(1,3):(0,4)}
        b.observed_demand={(1,2):5}
        parent=[(.71,bundle([1,2,2])),(.66,bundle([1,2]))]
        with patch.object(PremiumBot,"premium_options",return_value=parent):
            self.assertEqual(list(b.premium_options(None,1,2,bundle([2]))),parent)

    def test_invalid_coefficients(self):
        with self.assertRaises(ValueError):
            read_adaptive({"memory":True,"caution":0,"demand":0,"fallback":0})


class ConservativeTest(unittest.TestCase):
    def decision(self,action,seat,offer):
        return Conservative(SimpleNamespace(choose=lambda _:action)).choose(SimpleNamespace(seat=seat,offer=offer))

    def test_reject_target_losing_a_card_or_cancel_maker_losing_one(self):
        o=Offer(0,1,bundle([0]),bundle([1,2]))
        self.assertEqual(self.decision(Action("accept"),1,o).kind,"reject")
        self.assertEqual(self.decision(Action("confirm"),1,o).kind,"cancel")
        self.assertEqual(self.decision(Action("confirm"),0,o).kind,"confirm")
        counter=Offer(1,0,bundle([1,2]),bundle([0]))
        self.assertEqual(self.decision(Action("confirm"),1,counter).kind,"cancel")
        self.assertEqual(self.decision(Action("confirm"),0,counter).kind,"confirm")

    def test_counter_response_is_subject_to_same_trade_veto(self):
        o=Offer(0,1,bundle([0]),bundle([3,4]))
        self.assertEqual(self.decision(Action("counter",(0,bundle([1,2]),bundle([0]))),1,o).kind,"reject")
        self.assertEqual(self.decision(Action("counter",(0,bundle([1]),bundle([0]))),1,o).kind,"counter")


if __name__=="__main__":
    unittest.main()
