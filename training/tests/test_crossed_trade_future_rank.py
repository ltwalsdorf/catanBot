import unittest
from types import SimpleNamespace

import training
import train_crossed_trade_future_rank as t
from simulator import Action, Offer, bundle


class CrossedTradeFutureTest(unittest.TestCase):
    def test_unwrap_preserves_every_bot_and_observer(self):
        class Bot:
            def observe(self,v):
                pass
        original=[Bot() for _ in range(4)]
        sim=SimpleNamespace(bots=[original[0],*(t.Conservative(b) for b in original[1:])])
        t.install_ordinary(sim,0,True)
        self.assertEqual(sim.bots,original)
        self.assertEqual(sim.observer_seats,(0,1,2,3))
        self.assertEqual([x.__self__ for _,x in sim.observers],original)

    def test_veto_delegates_to_actual_prefix_policy_rule(self):
        offer=Offer(0,1,bundle([0]),bundle([1,2]))
        v=SimpleNamespace(offer=offer,seat=1)
        self.assertEqual(t.Conservative(t.FixedProposal(Action("accept"))).choose(v),Action("reject"))
        v.seat=0
        self.assertEqual(t.Conservative(t.FixedProposal(Action("confirm"))).choose(v),Action("confirm"))

    def test_three_heads_fit_same_positions_but_distinct_outcomes(self):
        r={"position":{"x":[0.],"tails":{"ordinary":[[[0,10,0],[1,11,0]]],
                                          "strict":[[[1,10,1],[0,11,1]]]}}}
        for k,expected in (("ordinary",1),("strict",-1),("pooled",0)):
            m=t.train([r],k)
            self.assertEqual(m["fit_positions"],1)
            self.assertAlmostEqual(t.predict(m,[0.]),expected/(1+.35/4))
