from dataclasses import replace
from math import comb
import unittest

from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_hidden_points import HiddenPointBot, HiddenPoints, point_probability, read_hidden
from planning_monopoly import Monopoly, MonopolyBot
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot, simulate
from simulator import Event, Game, ResourceObservation


class HiddenPointsTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),
                   Counteroffer(2,.3,.1,0),Monopoly(.5,.5,.5,2,2))

    def test_unweighted_matches_hypergeometric(self):
        self.assertAlmostEqual(point_probability(1,5,20,(0,0,0),0),1-comb(17,5)/comb(20,5))
        self.assertEqual(point_probability(3,5,20,(0,1),2),0)
        self.assertEqual(point_probability(1,2,2,(0,4),2),1)
        self.assertGreater(point_probability(1,5,20,(0,6),2),point_probability(1,5,20,(0,0),2))

    def test_public_history_changes_risk_and_play_consumes_old_slot(self):
        b=HiddenPointBot(*self.base,HiddenPoints(1,1,1,1,2))
        initial=replace(Game(45).view(),scores=(7,8,8,6),development_sizes=(0,1,1,0),
                        development_remaining=23)
        ev=lambda k,*d:Event(k,d)
        obs=lambda events:ResourceObservation(0,(0,)*5,(0,)*4,(19,)*5,tuple(events))
        cost=(0,0,1,1,1)
        b.observe(obs([ev("gain",1,cost),ev("buy",1,cost)]+[ev("turn",2)]*20+
                      [ev("gain",2,cost),ev("buy",2,cost)]))
        threat=b.hidden_threat(initial)
        self.assertGreater(threat[1],threat[2])
        self.assertEqual(threat[3],0)
        b.observe(obs([ev("development",1,"knight")]))
        self.assertEqual(b.hidden_threat(replace(initial,development_sizes=(0,0,1,0)))[1],0)

    def test_own_points_reduce_uncertainty_without_reading_rival_draw(self):
        b=HiddenPointBot(*self.base,HiddenPoints(1,1,1,1,2))
        g=Game(45)
        g.players[1].development=[("knight",2)]
        g.players[0].development=[("knight",1)]
        a=replace(g.view(),scores=(7,8,6,6),development_remaining=23)
        p=b.hidden_threat(a)[1]
        g.players[1].development=[("point",2)]
        self.assertEqual(b.hidden_threat(replace(g.view(),scores=a.scores,development_remaining=23))[1],p)
        g.players[0].development=[("point",1)]
        self.assertLess(b.hidden_threat(replace(g.view(),scores=a.scores,development_remaining=23))[1],p)

    def test_zero_weights_match_incumbent_actions(self):
        def trace(b):
            match,actions=simulate(75034,bots=[b,*[Bot(19+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(match.winner)
            return actions
        self.assertEqual(trace(HiddenPointBot(*self.base,HiddenPoints(0,0,0,0,2))),
                         trace(MonopolyBot(*self.base)))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            read_hidden(dict(block=1,steal=1,trade=1,race=1,age=float("nan")))
