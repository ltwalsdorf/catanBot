import unittest
from dataclasses import asdict

from planning_v2 import LearnedPlanningBot, PlanningParameters, parameters, production
from run import Bot, simulate
from simulator import Game


class OutcomePolicyTests(unittest.TestCase):
    def test_weights_round_trip_and_validation(self):
        original = PlanningParameters()
        self.assertEqual(parameters(asdict(original)), original)
        for wrong in (dict(asdict(original), road_value=float("inf")),
                      dict(asdict(original), road_value=True), {}):
            with self.assertRaises(ValueError):
                parameters(wrong)

    def test_setup_and_public_production(self):
        game = Game(47)
        player = LearnedPlanningBot(31, 0, PlanningParameters())
        self.assertIn(player.choose(game.view()), game.legal_actions())
        self.assertEqual(production(game.board, tuple(game.buildings), game.robber), ((0.0,)*5,)*4)

    def test_full_seeded_game_is_deterministic(self):
        def game_run():
            return simulate(2071002, bots=[LearnedPlanningBot(83, 0, PlanningParameters()),
                             *(Bot(83+i) for i in range(1,4))], resource_observers=True, limit=1500)
        game, actions = game_run()
        other, replay = game_run()
        self.assertIsNotNone(game.winner)
        self.assertEqual((game.winner, actions), (other.winner, replay))


if __name__ == "__main__":
    unittest.main()
