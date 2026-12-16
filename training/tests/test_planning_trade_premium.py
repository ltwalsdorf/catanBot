from dataclasses import replace
import unittest
from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_monopoly import Monopoly
from planning_snake import Snake
from planning_trade_premium import PremiumBot,TradePremium,read_premium
from planning_v2 import PlanningParameters
from simulator import Action,COSTS,Game,bundle,covers


class FixtureBot(PremiumBot):
    ceiling=3
    def beliefs(self,rival):
        return {(self.ceiling,0,0,1,3):1.}
    def own_value(self,view,rival,give,take):
        return 0. if sum(take)<2 else .3*sum(take)


class PremiumTests(unittest.TestCase):
    def build(self, ceiling, premium=1.5):
        b=FixtureBot(17,1,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.8,.3),
                     Counteroffer(1,1,.5,0),Monopoly(.6,.6,.5,.3,.2),TradePremium(.6,premium,0,1,2))
        b.ceiling=ceiling
        g=Game(67)
        g.phase="main"
        g.turn=10
        occupied={a for a,b,r in g.board.ports if r in (None,3)}
        occupied|={b for a,b,r in g.board.ports if r in (None,3)}
        g.buildings[next(i for i in range(len(g.buildings)) if i not in occupied)]=(0,1)
        g.transfer(None,0,bundle([0]*ceiling+[3,4,4,4]))
        g.transfer(None,1,bundle([3,3]))
        g.step(Action("offer",(1,bundle([0]),bundle([3]))))
        return b,g

    def test_asks_two_when_three_is_not_affordable(self):
        b,g=self.build(2)
        got=b.choose(g.view())
        self.assertEqual(got,Action("counter",(0,bundle([3]),bundle([0,0]))))
        g.step(got)
        g.step(Action("accept"))
        g.step(Action("confirm"))
        self.assertEqual(g.players[1].cards[0],2)
        g.check_invariants()

    def test_asks_three_when_rival_can_pay(self):
        b,g=self.build(3)
        self.assertEqual(b.choose(g.view()),Action("counter",(0,bundle([3]),bundle([0,0,0]))))

    def test_does_not_help_nine_point_rival_finish(self):
        b,g=self.build(3)
        got=b.choose(replace(g.view(),scores=(9,4,3,3)))
        if got.kind=="counter":
            _,give,take=got.args
            after=tuple(h+g-t for h,g,t in zip(g.players[0].cards,give,take))
            self.assertFalse(covers(after,COSTS["city"]))
        else:
            self.assertEqual(got.kind,"reject")

    def test_no_counter_loop(self):
        b,g=self.build(3)
        b.counter_seen=True
        self.assertEqual(b.choose(g.view()).kind,"reject")

    def test_reject_invalid_config(self):
        with self.assertRaises(ValueError):
            read_premium({"minimum":1})
