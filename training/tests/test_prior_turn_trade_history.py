import unittest

from simulator import Event,Game,Offer,bundle
import train_prior_turn_trade_history as job


class PriorTurnTradeHistoryTest(unittest.TestCase):
    def test_only_two_completed_maker_turns(self):
        r=Event("roll",(0,8))
        q=Event("offer",(Offer(0,1,bundle([0]),bundle([1])),))
        now=Event("offer",(Offer(0,2,bundle([0,0]),bundle([1])),))
        rows=job.prior_quotes([r,q,r,q,r,q,r,now],0)
        self.assertEqual([x[0] for x in rows],[1,2])
        f=job.history_features(rows,bundle([1]),bundle([0]))
        self.assertEqual((f[0],f[2],f[-1]),(.375,.375,1.))

    def test_retargeting_cancel_and_confirm_are_distinct(self):
        g=Game(55)
        give,take=bundle([0]),bundle([1])
        g.transfer(None,0,give)
        g.transfer(None,2,take)
        opening=tuple(tuple(p.cards) for p in g.players)
        g.emit("roll",0,8)
        g.trade("offer",(None,give,take),0)
        g.trade("reject",(),1)
        self.assertEqual(g.offer.target,2)
        self.assertEqual([e.kind for e in g.events].count("offer"),1)
        self.assertFalse(any(e.kind=="trade" for e in g.events))
        g.trade("accept",(),2)
        g.trade("cancel",(),0)
        self.assertEqual(tuple(tuple(p.cards) for p in g.players),opening)
        g.emit("roll",0,5)
        old=job.prior_quotes(g.view(0,seat=1).events,0)
        self.assertTrue(job.history_features(old,take,give)[0])
        g.trade("offer",(2,give,take),0)
        g.trade("accept",(),2)
        g.trade("confirm",(),0)
        self.assertEqual([e.kind for e in g.events].count("trade"),1)
        self.assertEqual(job.history_features(job.prior_quotes(g.view(0,seat=1).events,0),take,give)[0],0)

    def test_counter_is_a_distinct_quote_without_a_transfer(self):
        g=Game(56)
        give,take=bundle([0]),bundle([1])
        g.transfer(None,0,give)
        g.transfer(None,1,take)
        opening=tuple(tuple(p.cards) for p in g.players)
        g.trade("offer",(1,give,take),0)
        g.trade("counter",(0,take,bundle([0,0])),1)
        self.assertEqual(g.events[-1].kind,"counter")
        self.assertEqual(g.offer.take,bundle([0,0]))
        self.assertEqual(tuple(tuple(p.cards) for p in g.players),opening)
