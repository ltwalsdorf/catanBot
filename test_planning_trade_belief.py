import unittest
from math import fsum
from planning_trade_belief import (NAMES,TradeBeliefTracker,discard_probabilities,policy,read_config)
from resource_tracker import ResourceTracker
from run import Bot,Simulation
from simulator import Action,Event,Offer,ResourceObservation,ZERO,bundle
from test_planning_trade_defense import RELEASE


class TradeBeliefTests(unittest.TestCase):
    def make(self,evidence=True,strength=0.):
        tracker=TradeBeliefTracker(0,evidence,(0.,)*len(NAMES),strength)
        x,y,z=bundle([0]),bundle([1]),bundle([2])
        tracker._weights={(ZERO,x,y,z):.2,(ZERO,x,z,y):.3,(ZERO,y,x,z):.5}
        return tracker,x,y,z

    def push(self,tracker,*events):
        bank=(18,18,18,19,19)
        tracker.update(ResourceObservation(0,ZERO,(0,1,1,1),bank,events))

    def test_offer_proves_only_the_makers_payment(self):
        t,x,y,z=self.make()
        self.push(t,Event("offer",(Offer(1,2,x,y),)))
        self.assertAlmostEqual(t.hand_probabilities(1)[x],1.)
        self.assertAlmostEqual(t.hand_probabilities(2)[z],.6)
        self.assertAlmostEqual(t.hand_probabilities(2)[y],.4)

    def test_broadcast_reject_does_not_filter_but_actual_acceptor_does(self):
        t,x,y,z=self.make()
        self.push(t,Event("offer",(Offer(1,2,x,y),)),Event("reject",(2,)))
        self.assertAlmostEqual(t.hand_probabilities(2)[y],.4)
        self.push(t,Event("accept",(3,)))
        self.assertEqual(t.hand_probabilities(3),{y:1.})
        self.assertEqual(t.hand_probabilities(2),{z:1.})

    def test_counter_replaces_pending_quote_and_filters_actual_payer(self):
        t,x,y,z=self.make()
        self.push(t,Event("offer",(Offer(1,2,x,y),)),Event("counter",(Offer(2,1,z,x),)))
        self.assertEqual(t.hand_probabilities(2),{z:1.})
        self.push(t,Event("accept",(1,)),Event("cancel",(2,)))
        self.assertIsNone(t.pending)

    def test_discard_mixture_preserves_support_and_normalization(self):
        hand=bundle([0,0,1,1,2,3,4,4,4])
        weights=(1.,)*len(NAMES)
        p=discard_probabilities(hand,4,weights,1.)
        self.assertAlmostEqual(fsum(z for _,z in p),1.)
        self.assertTrue(all(z>0. and sum(d)==4 for d,z in p))

    def test_true_hands_remain_possible_in_both_observer_paths(self):
        for i,fast in enumerate((True,False)):
            seed=8455100+i
            cfg=RELEASE|{"architecture":"planning-trade-belief-v1",
                         "trade_belief":{"evidence":True,"discard_weights":[.7]*len(NAMES),"discard_strength":1.}}
            bots=[policy(seed*4+j,j,cfg) for j in range(4)]
            s=Simulation(seed,bots,resource_observers=fast)
            for _ in range(3000):
                if s.game.winner is not None:break
                b,v=s.decision();s.advance(b.choose(v))
                h=tuple(tuple(p.cards) for p in s.game.players)
                self.assertTrue(all(b.tracker.joint_probability(h)>0. for b in bots))
            self.assertIsNotNone(s.game.winner)
            self.assertIn("offer",{a.kind for a in s.actions})

    def test_reject_bool_strength(self):
        with self.assertRaises(ValueError):
            read_config({"evidence":True,"discard_weights":[0.]*len(NAMES),"discard_strength":True})


if __name__=="__main__":unittest.main()
