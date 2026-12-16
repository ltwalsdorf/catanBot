import json
import unittest

from board import COAST, EDGES, INCIDENT, POINTS, TILES
from run import Bot, replay, simulate
from simulator import Action, Game, SETUP, bundle


class RulesTests(unittest.TestCase):
    def give(self, game, seat, *cards):
        game.transfer(None, seat, bundle(cards))

    def test_board_and_opening_snake(self):
        self.assertEqual((len(POINTS), len(EDGES), len(TILES), len(COAST)), (54, 72, 19, 30))
        game = Game(3)
        actors = []
        bots = [Bot(i) for i in range(4)]
        for _ in range(8):
            view = game.view()
            actors.append(view.seat)
            settlement = bots[view.seat].choose(view)
            game.step(settlement)
            road = bots[view.seat].choose(game.view())
            self.assertIn(road.args[0], INCIDENT[settlement.args[0]])
            game.step(road)
        self.assertEqual(tuple(actors), SETUP)
        self.assertEqual((game.active, game.phase), (0, "roll"))
        self.assertEqual([e.data[0] for e in game.events if e.kind == "gain"], [3, 2, 1, 0])
        game.check_invariants()

    def test_trade_counter_confirmation_and_conservation(self):
        game = Game()
        game.phase = "main"
        self.give(game, 0, 0, 0)
        self.give(game, 1, 1, 1)
        wood, brick = bundle([0]), bundle([1])
        game.step(Action("offer", (1, wood, brick)))
        game.step(Action("counter", (0, brick, bundle([0, 0]))))
        game.step(Action("accept"))
        self.assertEqual(game.players[0].cards, [2, 0, 0, 0, 0])
        game.step(Action("confirm"))
        self.assertEqual(game.players[0].cards, [0, 1, 0, 0, 0])
        self.assertEqual(game.players[1].cards, [2, 1, 0, 0, 0])
        game.check_invariants()

    def test_reject_and_cancel_do_not_transfer_cards(self):
        game = Game()
        game.phase = "main"
        self.give(game, 0, 0)
        self.give(game, 2, 1)
        offer = Action("offer", (None, bundle([0]), bundle([1])))
        game.step(offer)
        self.assertEqual(game.actor, 1)
        self.assertNotIn(Action("accept"), game.legal_actions())
        with self.assertRaises(ValueError):
            game.step(Action("accept"))
        game.step(Action("reject"))
        self.assertEqual(game.actor, 2)
        game.step(Action("accept"))
        game.step(Action("cancel"))
        self.assertEqual(game.players[0].cards, [1, 0, 0, 0, 0])
        self.assertEqual(game.players[2].cards, [0, 1, 0, 0, 0])

    def test_discard_and_steal_visibility(self):
        game = Game(dice=[7], public_discards=False)
        game.phase = "roll"
        self.give(game, 1, *([1]*9))
        tile = next(i for i in range(19) if i != game.robber)
        game.buildings[TILES[tile][0]] = (1, 1)
        game.step(Action("roll"))
        game.step(Action("discard", bundle([1]*4)))
        game.step(Action("robber", (tile, 1)))
        self.assertEqual(game.players[1].cards[1], 4)
        self.assertEqual(game.players[0].cards[1], 1)
        for seat in range(4):
            kinds = [e.kind for e in game.view(seat=seat).events]
            self.assertIn("steal", kinds)
            self.assertEqual("stolen_resource" in kinds, seat in (0, 1))
            self.assertEqual("discard_cards" in kinds, seat == 1)
        game.check_invariants()

    def test_shortage_with_multiple_claimants(self):
        initial = Game()
        tile = next(i for i, number in enumerate(initial.board.numbers) if number)
        number = initial.board.numbers[tile]
        game = Game(board=initial.board, dice=[number])
        game.phase = "roll"
        resource = game.board.resources[tile]
        game.buildings[TILES[tile][0]] = (0, 2)
        game.buildings[TILES[tile][2]] = (1, 1)
        self.give(game, 3, *([resource]*18))
        game.step(Action("roll"))
        self.assertEqual(game.bank[resource], 1)
        self.assertFalse(any(game.players[0].cards))
        self.assertFalse(any(game.players[1].cards))

    def test_port_and_dev_card_timing(self):
        game = Game(deck=["knight"])
        game.phase = "main"
        a, _, resource = next(port for port in game.board.ports if port[2] is not None)
        game.buildings[a] = (0, 2)
        self.give(game, 0, resource, resource, 2, 3, 4)
        game.step(Action("bank", (resource, (resource+1)%5)))
        game.step(Action("buy"))
        self.assertNotIn(Action("knight"), game.legal_actions())
        self.assertNotIn("draw", [e.kind for e in game.view(seat=1).events])
        game.turn = 4
        game.phase = "roll"
        game.step(Action("knight"))
        game.step(game.legal_actions()[0])
        self.assertEqual(game.phase, "roll")
        self.assertNotIn(Action("knight"), game.legal_actions())
        game.check_invariants()

    def test_monopoly_and_year_of_plenty(self):
        game = Game()
        game.phase = "main"
        game.turn = 4
        game.players[0].development.extend([("monopoly", 0), ("plenty", 0)])
        self.give(game, 1, 4, 4)
        self.give(game, 2, 4)
        game.step(Action("monopoly", (4,)))
        self.assertEqual(game.players[0].cards[4], 3)
        self.assertEqual(game.players[1].cards[4] + game.players[2].cards[4], 0)
        plenty = Action("plenty", bundle([3, 3]))
        self.assertNotIn(plenty, game.legal_actions())
        game.turn = 8
        game.played = False
        game.step(plenty)
        self.assertEqual(game.players[0].cards[3], 2)
        game.check_invariants()

    def test_only_knight_can_be_played_before_roll(self):
        game = Game(dice=[6])
        game.phase = "roll"
        game.turn = 4
        game.buildings[0] = (0, 1)
        game.players[0].development.extend(
            [(kind,0) for kind in ("knight","monopoly","plenty","roads","point")])
        self.assertEqual(game.legal_actions(), [Action("roll"), Action("knight")])
        for action in (Action("monopoly",(4,)), Action("plenty",bundle([0,1])), Action("roads")):
            with self.assertRaises(ValueError):
                game.step(action)
        game.step(Action("roll"))
        self.assertTrue({"knight","monopoly","plenty","roads"}.issubset(
            {action.kind for action in game.legal_actions()}))
        self.assertNotIn("point", {action.kind for action in game.legal_actions()})
        self.assertEqual(game.score(0, True),2)

    def test_road_building_returns_to_post_roll(self):
        game = Game()
        game.phase = "main"
        game.turn = 4
        game.players[0].development.append(("roads", 0))
        game.buildings[0] = (0, 1)
        game.step(Action("roads"))
        game.step(game.legal_actions()[0])
        game.step(game.legal_actions()[0])
        self.assertEqual(game.roads.count(0), 2)
        self.assertEqual(game.phase, "main")
        self.assertFalse(any(game.players[0].cards))
        game.check_invariants()

    def test_road_block_and_ties(self):
        game = Game()
        tile = TILES[0]
        for v, w in zip(tile[:5], tile[1:]):
            game.roads[EDGES.index(tuple(sorted((v, w))))] = 0
        self.assertEqual(game.longest_road(0), 5)
        game.buildings[tile[2]] = (1, 1)
        self.assertEqual(game.longest_road(0), 3)
        self.assertEqual(game.award([5, 5, 0, 0], 5, 0), 0)
        self.assertIsNone(game.award([5, 5, 0, 0], 5, None))

    def test_private_victory_points_and_active_seat(self):
        game = Game(deck=["point"])
        game.phase = "main"
        for vertex in (0, 4, 8, 12):
            game.buildings[vertex] = (0, 2)
        game.buildings[16] = (0, 1)
        self.give(game, 0, 2, 3, 4)
        game.step(Action("buy"))
        self.assertEqual(game.winner, 0)
        self.assertEqual(game.score(0), 9)
        self.assertEqual(game.score(0, True), 10)


class SimulationTests(unittest.TestCase):
    def test_complete_games_and_json_replay(self):
        for seed, balanced in [(0, False), (1, False), (2, True)]:
            with self.subTest(seed=seed, balanced=balanced):
                game, actions = simulate(seed, balanced=balanced)
                self.assertIsNotNone(game.winner)
                self.assertTrue(any(e.kind == "trade" for e in game.events))
                record = json.loads(json.dumps({
                    "seed": seed, "balanced": balanced, "winner": game.winner,
                    "actions": [(a.kind, a.args) for a in actions],
                }))
                result = replay(record)
                self.assertEqual(result.events, game.events)
                self.assertEqual(result.players, game.players)


if __name__ == "__main__":
    unittest.main()
