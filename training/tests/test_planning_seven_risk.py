import unittest
from dataclasses import replace

from board import TILES
from planning_cards import Cards
from planning_counteroffer import Counteroffer
from planning_monopoly import Monopoly, MonopolyBot
from planning_seven_risk import SevenRisk, SevenRiskBot, expected_loss, gain_distribution, read_risk
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot, simulate
from simulator import Action, Game


class SevenRiskTest(unittest.TestCase):
    def setUp(self):
        self.base = (73, 0, PlanningParameters(), Snake(.8,.7,.4,.6,.5,.3),
                     Cards(0,.95,.15), Counteroffer(2,.3,.1,0), Monopoly(.5,.5,.5,2,2))

    def test_first_seven_stops_forecast(self):
        self.assertEqual(expected_loss(((0,30),),7,4), 0)
        self.assertAlmostEqual(expected_loss(((0,30),),8,4), 4*(1-(5/6)**4))
        self.assertAlmostEqual(expected_loss(((1,30),),7,2), 4*5/36)

    def test_empty_bank_and_blocked_tile_give_no_cards(self):
        g = Game(34)
        t = next(i for i,n in enumerate(g.board.numbers) if n)
        v = TILES[t][0]
        buildings = tuple((0,2) if i==v else None for i in range(len(g.buildings)))
        r = g.board.resources[t]
        bank = tuple(19 if i==r else 0 for i in range(5))
        self.assertEqual(gain_distribution(g.board,buildings,t,(0,)*5,0), ((0,30),))
        positive_mass = lambda dist: sum(p for c,p in dist if c)
        self.assertGreater(positive_mass(gain_distribution(g.board,buildings,-1,bank,0)),
                           positive_mass(gain_distribution(g.board,buildings,t,bank,0)))

    def test_bank_trade_relieves_eight_card_exposure(self):
        g = Game(43)
        g.phase = "main"
        g.players[0].cards = [4,1,1,1,1]
        view = g.view()
        bank = Action("bank",(0,4))
        self.assertIn(bank,view.actions)
        control = MonopolyBot(*self.base)
        variant = SevenRiskBot(*self.base,SevenRisk(1,1,1,1,1))
        self.assertAlmostEqual(variant.score(view,bank)-control.score(view,bank),4/6)
        self.assertEqual(variant.score(view,Action("end")),control.score(view,Action("end")))

    def test_preturn_monopoly_risk_not_a_main_phase_penalty(self):
        g = Game(44)
        g.players[0].cards = [2,2,1,1,1]
        g.players[1].cards = [3,0,0,0,0]
        g.bank = [14,17,18,18,18]
        view = replace(g.view(),phase="roll")
        a = Action("monopoly",(0,))
        b = SevenRiskBot(*self.base,SevenRisk(0,0,0,1,1))
        control = MonopolyBot(*self.base)
        self.assertAlmostEqual(control.score(view,a)-b.score(view,a), 5/6)
        main = replace(view,phase="main")
        self.assertEqual(b.score(main,a),control.score(main,a))

    def test_zero_weights_reproduce_all_actions(self):
        def trace(b):
            match,actions = simulate(75033,bots=[b,*[Bot(19+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(match.winner)
            return actions
        self.assertEqual(trace(SevenRiskBot(*self.base,SevenRisk(0,0,0,0,4))),
                         trace(MonopolyBot(*self.base)))

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):
            read_risk(dict(bank=1,road=1,buy=1,gain=1,horizon=5))
