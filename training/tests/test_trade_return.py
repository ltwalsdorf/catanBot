from types import SimpleNamespace as N
from unittest import TestCase
from planning_trade_return import WIDTH,adjust,config,build_features,TradeReturnBot
from train_trade_return import read_trace,reward
from simulator import COSTS,Offer,bundle

class TradeReturnTests(TestCase):
    def test_explicit_config_and_bounded_adjustment(self):
        self.assertEqual(config({"weights":[0.]*WIDTH,"scale":2})[-1],2)
        for bad in (float("nan"),6,True):
            with self.assertRaises(ValueError):config({"weights":[0.]*WIDTH,"scale":bad})
        self.assertEqual(adjust(2,[1.],[100.],1),2.7)
        self.assertEqual(adjust(2,[1.],[-100.],1),1.3)
        self.assertEqual(adjust(2,[1.],[3.],1,3.),2.)
    def test_define_real_build_change(self):
        a=COSTS["city"];b=list(a);b[3]-=1
        self.assertEqual(build_features(N(development_remaining=0),(a,),tuple(b),a)[1:4],(1.,0.,0.))
        self.assertEqual(build_features(N(development_remaining=0),(a,),a,tuple(b))[1:4],(0.,1.,0.))
    def test_acceptance_without_transfer_does_not_count(self):
        request=N(args=(1,bundle([0]),bundle([1,1])))
        q=Offer(0,*request.args)
        ev=[N(kind="offer",data=(q,)),N(kind="accept",data=(1,)),N(kind="cancel",data=(0,)),
            N(kind="turn",data=(1,)),N(kind="trade",data=(q,))]
        self.assertEqual(read_trace(N(events=ev),0,7,0,request),[0,0,0,0,0,7])
    def test_exact_vs_swapped_replied_deal_and_actual_build(self):
        request=N(args=(1,bundle([0]),bundle([1,1])))
        counter=Offer(1,0,bundle([1,1,1]),bundle([0]))
        ev=[N(kind="trade",data=(counter,)),N(kind="build",data=(0,"city"))]
        self.assertEqual(read_trace(N(events=ev),0,7,0,request),[1,0,2,1,0,7])
        self.assertGreater(reward([1,1,1,1,0,1,0,0,0,8],"return"),
                           reward([1,1,0,0,0,0,1,0,0,8],"return"))
    def test_ordinary_quote_change_preserves_proof(self):
        self.assertTrue(issubclass(TradeReturnBot,__import__("planning_winning_offer").WinningOfferBot))
