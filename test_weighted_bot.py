from dataclasses import replace
import unittest

from board import EDGES, TILES
from simulator import Action, Game, bundle
from weighted_bot import PLANNING_WEIGHTS, WeightedBot


class RobberTests(unittest.TestCase):
    def test_robber_favors_the_victim_whose_card_completes_a_city(self):
        game = Game()
        game.phase = "robber"
        tile = next(t for t in range(len(TILES)) if t != game.robber)
        first, _, second, *_ = TILES[tile]
        game.buildings[first] = (1, 1)
        game.buildings[second] = (2, 1)
        home = next(v for v in range(len(game.buildings)) if v not in TILES[tile])
        game.buildings[home] = (0, 1)
        for seat, resources in enumerate(([3, 3, 4, 4], [4], [0])):
            cards = bundle(resources)
            game.transfer(None, seat, cards)
            game.emit("gain", seat, cards)

        ore = Action("robber", (tile, 1))
        wood = Action("robber", (tile, 2))
        view = replace(game.view(), actions=(wood, ore))
        baseline = WeightedBot(0, 0, PLANNING_WEIGHTS)
        self.assertEqual(baseline.score(view, ore), baseline.score(view, wood))
        weights = replace(PLANNING_WEIGHTS, robber_hand=1)
        candidate = WeightedBot(0, 0, weights)
        candidate.observe(view)
        self.assertEqual(candidate.choose(view), ore)
        untracked = WeightedBot(0, 0, weights, use_tracker=False)
        self.assertEqual(untracked.score(view, ore), baseline.score(view, ore))


class AwardRaceTests(unittest.TestCase):
    def test_fifth_connected_road_can_win_immediately(self):
        game = Game()
        tile = TILES[0]
        ring = [EDGES.index(tuple(sorted((a, b)))) for a, b in zip(tile, tile[1:] + tile[:1])]
        for edge in ring[:4]:
            game.roads[edge] = 0
        bot = WeightedBot(0, 0, replace(PLANNING_WEIGHTS, road_race=1))
        view = replace(game.view(), scores=(8, 5, 0, 0))
        counts = tuple(game.longest_road(seat) for seat in range(4))
        self.assertEqual(counts, (4, 0, 0, 0))
        self.assertEqual(bot.road_race_bonus(view, ring[4], counts), 100)

        game.buildings[tile[2]] = (1, 1)
        view = replace(game.view(), scores=(8, 5, 0, 0))
        blocked_counts = tuple(game.longest_road(seat) for seat in range(4))
        self.assertLess(bot.road_race_bonus(view, ring[4], blocked_counts), 5)

    def test_army_bonus_respects_incumbent_and_knight_availability(self):
        game = Game()
        game.players[0].knights = 2
        game.players[1].knights = 3
        game.army_award = 1
        bot = WeightedBot(0, 0, replace(PLANNING_WEIGHTS, army_race=1))
        view = replace(game.view(), scores=(8, 7, 0, 0))
        knight = Action("knight")
        self.assertEqual(bot.score(view, knight), 20)
        ahead = replace(view, knights_played=(3, 3, 0, 0))
        self.assertEqual(bot.score(ahead, knight), 118)
        self.assertGreater(bot.knight_purchase_bonus(view), 0)
        exhausted = replace(view, knights_played=(2, 3, 5, 4))
        self.assertEqual(bot.knight_purchase_bonus(exhausted), 0)


if __name__ == "__main__":
    unittest.main()
