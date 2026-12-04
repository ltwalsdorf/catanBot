import unittest

from resource_tracker import ResourceTracker
from run import simulate
from simulator import Action, Game, SEATS, bundle


class ResourceTrackerTests(unittest.TestCase):
    def test_hidden_steal_weights_and_spending_resolves_it(self):
        game = Game()
        tracker = ResourceTracker(2)
        cards = bundle([3, 3, 4])
        game.transfer(None, 1, cards)
        game.emit("gain", 1, cards)
        tracker.update(game.view(seat=2))

        offset = len(game.events)
        wheat = bundle([3])
        ore = bundle([4])
        game.transfer(1, 0, wheat)
        game.emit("steal", 0, 1)
        game.emit("stolen_resource", 0, 1, 3, viewers=(0, 1))
        tracker.update(game.view(offset, seat=2))

        self.assertAlmostEqual(tracker.afford_probability(0, wheat), 2/3)
        self.assertAlmostEqual(tracker.afford_probability(0, ore), 1/3)
        self.assertAlmostEqual(tracker.expected_counts(0)[3], 2/3)
        impossible = (wheat, bundle([3, 3]), bundle([]), bundle([]))
        self.assertEqual(tracker.joint_probability(impossible), 0)

        offset = len(game.events)
        game.transfer(1, None, ore)
        game.emit("build", 1, "city", 0, ore)
        tracker.update(game.view(offset, seat=2))
        self.assertEqual(tracker.hand_probabilities(0), {wheat: 1.0})

    def test_hidden_discard_respects_visible_bank(self):
        game = Game(public_discards=False)
        tracker = ResourceTracker(2)
        cards = bundle([0, 0, 1, 1, 2, 2, 3, 4])
        game.transfer(None, 1, cards)
        game.emit("gain", 1, cards)
        tracker.update(game.view(seat=2))

        offset = len(game.events)
        game.phase = "discard"
        game.discards = [1]
        game.step(Action("discard", bundle([0, 1, 2, 4])))
        observation = game.view(offset, seat=2)
        self.assertEqual([e.kind for e in observation.events], ["discard"])
        tracker.update(observation)
        self.assertEqual(tracker.hand_probabilities(1), {bundle([0, 1, 2, 3]): 1.0})

    def test_replay_from_every_seat_after_every_action(self):
        for seed, balanced, public_discards in [(0, False, True), (42, True, True),
                                                (2026, False, False)]:
            with self.subTest(seed=seed, balanced=balanced, public_discards=public_discards):
                result, actions = simulate(seed, balanced=balanced)
                self.assertIsNotNone(result.winner)
                game = Game(seed, balanced=balanced, public_discards=public_discards)
                trackers = [ResourceTracker(seat) for seat in SEATS]
                for index, action in enumerate(actions):
                    offset = len(game.events)
                    game.step(action)
                    actual = tuple(tuple(player.cards) for player in game.players)
                    for seat, tracker in enumerate(trackers):
                        tracker.update(game.view(offset, seat=seat))
                        self.assertGreater(tracker.joint_probability(actual), 0,
                                           (index, seat, action))
                self.assertEqual(game.winner, result.winner)


if __name__ == "__main__":
    unittest.main()
