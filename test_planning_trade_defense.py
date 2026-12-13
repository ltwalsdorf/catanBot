import unittest
from unittest.mock import patch
from board import NEIGHBORS
from planning_trade_defense import active_seat,payer_bundles,policy,read_defense
from planning_trade_premium import PremiumBot
from simulator import Action,Game,bundle

RELEASE={
 "architecture":"planning-trade-defense-v1",
 "parameters":{"production":1.3,"diversity":1.2,"city_resources":.35,"road_value":.95,
               "road_reserve":.6,"buy_value":2.,"army":1.05,"road_award":.45,
               "trade":1.05,"trade_rival":.35,"robber":.5},
 "snake":{"forecast":1.25084,"synergy":.46095,"road":.05037,"city":1.61618,"port":.28155,"floor":.07579},
 "cards":{"monopoly":0,"plenty":1.55416,"knight":.00788},
 "counteroffer":{"counter":2,"risk":.3,"urgency":.1,"breadth":0},
 "monopoly":{"conversion":1.45536,"denial":.82973,"surplus":.15845,"patience":3.91876,"early":1.62195},
 "trade_premium":{"minimum":1.08527,"premium":.34115,"opening":2.31123,"scarcity":.90677,"protection":1.58656},
 "trade_defense":{"loss":2.2,"own_build":1.5,"opponent":1.5,"immediate_threat":3.8,"reserve":.2}
}


def nine(game,seat):
    for level in (2,2,2,1,1,1):
        v=next(i for i,p in enumerate(game.buildings) if p is None and
               all(game.buildings[t] is None for t in NEIGHBORS[i]))
        game.buildings[v]=(seat,level)
    assert game.score(seat)==9


class DefenseTest(unittest.TestCase):
    def test_active_counter_target_pays_offer_take_and_can_build_to_win(self):
        g=Game(411);g.phase="main";nine(g,0)
        g.transfer(None,0,bundle([0,0,3,3,4,4]))
        g.transfer(None,1,bundle([2,4]))
        g.step(Action("offer",(1,bundle([0]),bundle([2]))))
        g.step(Action("counter",(0,bundle([4]),bundle([0,0]))))
        b=policy(14,0,RELEASE)
        b.tracker=None
        self.assertEqual(active_seat(g.view()),g.active)
        self.assertEqual(payer_bundles(g.offer,0),(1,bundle([0,0]),bundle([4])))
        self.assertEqual(b.choose(g.view()),Action("accept"))
        g.step(b.choose(g.view()))
        self.assertEqual(g.offer.maker,1)
        self.assertEqual(g.actor,0)
        self.assertEqual(payer_bundles(g.offer,0),(1,bundle([0,0]),bundle([4])))
        self.assertEqual(b.choose(g.view()),Action("confirm"))
        g.step(b.choose(g.view()))
        g.step(next(a for a in g.legal_actions() if a.kind=="city"))
        self.assertEqual(g.winner,0)

    def test_off_turn_nine_cannot_beat_the_active_rival_to_tenth_point(self):
        g=Game(815);g.phase="main";nine(g,0);nine(g,1)
        g.transfer(None,0,bundle([3,3,3,4]))
        g.transfer(None,1,bundle([3,4,4,4,4,4]))
        g.step(Action("offer",(1,bundle([3]),bundle([4,4]))))
        b=policy(3,1,RELEASE)
        self.assertEqual(active_seat(g.view()),0)
        actual_trade=payer_bundles(g.offer,1)
        b.beliefs=lambda seat:{(0,0,0,3,1):1.}
        self.assertEqual(b.assess(g.view(),*actual_trade),(False,False))
        def accepted_if_permitted(_,view):
            return Action("accept") if Action("accept") in view.actions else Action("reject")
        with patch.object(PremiumBot,"choose",accepted_if_permitted):
            self.assertEqual(b.choose(g.view()),Action("reject"))
            g.step(b.choose(g.view()))
        self.assertIsNone(g.offer)

    def test_equal_or_profitable_trade_delegates_unchanged(self):
        g=Game(179);g.phase="main"
        g.transfer(None,0,bundle([0,0]))
        g.transfer(None,1,bundle([1]))
        g.step(Action("offer",(1,bundle([0,0]),bundle([1]))))
        b=policy(3,1,RELEASE)
        with patch.object(b,"assess",side_effect=AssertionError("wrong payer")), \
             patch.object(PremiumBot,"choose",return_value=Action("accept")):
            self.assertEqual(b.choose(g.view()),Action("accept"))

    def test_validation(self):
        malformed=RELEASE["trade_defense"]|{"loss":float("nan")}
        with self.assertRaises(ValueError):read_defense(malformed)

if __name__=="__main__":unittest.main()
