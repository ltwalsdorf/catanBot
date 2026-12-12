from copy import deepcopy
import unittest
from unittest.mock import patch
from planning_rival_clock import FEATURES,PAIR,assess,dice_income,policy,vector
from planning_winning_offer import WinningOfferBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine

def bot_factory():
    w=[0.]*len(FEATURES);w[FEATURES.index("ready_points")]=3.
    u=[0.]*len(PAIR);u[PAIR.index("risk_change")]=1.
    return policy(42,0,RELEASE|{"architecture":"planning-rival-clock-v1",
      "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
      "winning_offer":{"max_pay":3,"min_close":.12},
      "rival_clock":{"risk":w,"choice":u,"floor":.03,"min_risk":.2}})

def trade():
    g=Game(8815123);g.active=1;g.turn=5;g.phase="main";nine(g,1)
    g.transfer(None,1,bundle([0,3,3,4,4]))
    g.transfer(None,0,bundle([4]))
    return g

class ClockTests(unittest.TestCase):
    def test_lethal_trade_is_rejected_without_a_transfer(self):
        g=trade()
        give,take=bundle([0]),bundle([4])
        g.step(Action("offer",(0,give,take)))
        b=bot_factory();b.beliefs=lambda p:{tuple(g.players[p].cards):1.}
        v=g.view()
        decline,pre,post,x=assess(b,v,Action("accept"))
        self.assertEqual(decline.kind,"reject")
        self.assertEqual(pre[FEATURES.index("ready_points")],0.)
        self.assertEqual(post[FEATURES.index("ready_points")],1.)
        with patch.object(WinningOfferBot,"choose",return_value=Action("accept")):
            self.assertEqual(b.choose(v),decline)
        h=v.hand
        g.step(decline);self.assertEqual(h,g.view(seat=0).hand)

    def test_baseline_guaranteed_win_is_preserved(self):
        from test_planning_commit_finish import trade_position
        g=trade_position(True)
        b=bot_factory()
        self.assertEqual(b.choose(g.view()),Action("confirm"))
        self.assertTrue(b.last_certificate)
        self.assertFalse(b.last_clock)

    def test_rival_hidden_allocation_does_not_change_features(self):
        g=trade()
        g.transfer(None,2,bundle([1]));g.transfer(None,3,bundle([2]))
        b=bot_factory();b.beliefs=lambda p:{(1,0,0,2,2):1.} if p==1 else {}
        old=g.view(seat=0);h=deepcopy(g)
        h.players[2].cards,h.players[3].cards=h.players[3].cards,h.players[2].cards
        self.assertEqual(old,h.view(seat=0))
        self.assertEqual(vector(b,old,1),vector(b,h.view(seat=0),1))

    def test_correlated_roll_is_identical_to_actual_engine_stock(self):
        g=trade();g.phase="roll"
        for r,_,inc in dice_income(g.board,tuple(g.buildings),g.robber,tuple(g.bank),1):
            if r==7:continue
            h=deepcopy(g);h.dice=iter([r]);before=tuple(h.players[1].cards);h.step(Action("roll"))
            self.assertEqual(inc,tuple(x-y for x,y in zip(h.players[1].cards,before)))

if __name__=="__main__":unittest.main()
