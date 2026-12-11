import unittest
from dataclasses import replace
from math import nan

from planning_trade import Trade, TradePlanningBot, horizon, read_trade, rival_delta
from planning_v2 import LearnedPlanningBot, PlanningParameters
from run import Bot, simulate
from simulator import COSTS, Game, bundle


class TradePlanningTest(unittest.TestCase):
    def test_no_weights_reproduce_entire_incumbent_game(self):
        def run(player):
            return simulate(316, bots=[player]+[Bot(110+i) for i in range(1,4)],
                            resource_observers=True)
        base = PlanningParameters()
        g1, x = run(LearnedPlanningBot(44, 0, base))
        g2, y = run(TradePlanningBot(44,0,base,Trade()))
        self.assertEqual(x, y)
        self.assertEqual(g1.winner, g2.winner)

    def test_rare_missing_input_costs_more_time(self):
        want = COSTS["buy"]
        no_ore = bundle([2, 3])
        no_grain = bundle([2, 4])
        rates = (0, 0, .25, .30, .04)
        self.assertGreater(horizon(no_ore, want, rates), horizon(no_grain, want, rates))
        self.assertEqual(horizon(want, want, rates), 0)

    def test_leader_penalty_conditions_on_affordability(self):
        player = TradePlanningBot(44,0,PlanningParameters(),Trade(protection=1))
        view = replace(Game(7).view(), hand=bundle([4,4]), scores=(7,9,0,0))
        give, take = bundle([4]), bundle([0])
        # The rival can spare lumber and is one ore from buying.
        can_pay = bundle([0,2,3])
        cannot_pay = bundle([2,3])
        self.assertGreater(rival_delta(can_pay, give, take, (("buy",1.4),)), 0)
        anchor = player.exchange_value(view, 1, give, take)
        player._belief[1] = {cannot_pay: 1}
        self.assertEqual(player.exchange_value(view,1,give,take), anchor)
        player._belief[1] = {can_pay:.1, cannot_pay:.9}
        guarded=player.exchange_value(view,1,give,take)
        self.assertLess(guarded,anchor)
        player._belief[1] = {can_pay:1}
        self.assertAlmostEqual(player.exchange_value(view,1,give,take),guarded)

    def test_nonfinite_parameters_rejected(self):
        with self.assertRaises(ValueError):
            read_trade({"tempo":nan, "protection":0, "reserve":0})
