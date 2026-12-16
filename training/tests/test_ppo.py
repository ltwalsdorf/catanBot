from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

if find_spec("torch") is None:
    raise unittest.SkipTest("PPO tests require the optional PyTorch dependency")

import torch

from batched_ppo import simulate_batch
from benchmark_ppo import paired_difference, tournament_candidate
from board import EDGES, INCIDENT, TILES, TOUCHES
from evolve_ppo import update_policy
from mutate_ppo import mutate_policy
from ppo_policy import ActorCritic, PpoBot, action_groups, candidates
from ppo_beliefs import opponent_affordability, robber_details
from ppo_opening import OPENING_DETAIL_SIZE, opening_details
from ppo_road import RoadFeatures
from ppo_trade import TradeFeatures
from road_policy import SettlementRoadOverrideBot
from road_rollouts import fork_simulation
from run import Bot, Simulation, simulate
from simulator import Action, Game, SEATS, bundle
from strategy_policy import ActionReranker, plan_candidates, production
from tournament import OPPONENTS, tournament_bots
from tournament_evolution import mutate_weights, rotated_lineups, weight_changes
from train_ppo import (Demonstrator, batch_distributions, episode_advantages, evaluation_bot, evaluation_bots,
                       load_checkpoint, policy_change, ppo_update, save_checkpoint, training_bots)
from weighted_bot import PLANNING_WEIGHTS, WeightedBot


class PpoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_trade_candidates_use_the_actors_hand_and_do_not_reveal_the_recipient_hand(self):
        game = Game()
        game.phase = "main"
        game.transfer(None, 0, bundle([0, 0]))
        game.transfer(None, 1, bundle([3]))
        offers = list(candidates(game.view(), -1, -1))
        missing_from_recipient = Action("offer", (1, bundle([0]), bundle([4])))
        self.assertIn(missing_from_recipient, offers)
        self.assertTrue(all(action.args[1] == bundle([0])
                            for action in offers if action.kind == "offer"))
        for action in offers:
            game.validate(action)
        self.assertFalse(any(action.kind == "offer"
                             for action in candidates(game.view(), game.turn, -1)))

    def test_trade_features_recognize_city_completion_without_masking_other_offers(self):
        game = Game()
        game.phase = "main"
        game.buildings[0] = (0, 1)
        for seat, resources in enumerate(([0, 0, 3, 3, 4, 4], [4])):
            cards = bundle(resources)
            game.transfer(None, seat, cards)
            game.emit("gain", seat, cards)

        bot = PpoBot(ActorCritic(trade_features=True), 1, 0)
        view = game.view()
        bot.observe(view)
        groups, _ = action_groups(view, -1, -1)
        features = TradeFeatures(view, bot.tracker, groups)
        useful = Action("offer", (1, bundle([0]), bundle([4])))
        unhelpful = Action("offer", (1, bundle([4]), bundle([1])))
        self.assertGreater(features.details[useful][0], 0)
        self.assertLess(features.details[unhelpful][0], 0)
        self.assertGreater(features.summary[0], 0)
        self.assertIn(unhelpful, tuple(candidates(view, -1, -1)))
        game.validate(bot.choose(view))

    def test_road_features_detect_winning_route_and_blocked_route(self):
        game = Game()
        game.phase = "main"
        vertices = TILES[0]
        ring = [EDGES.index(tuple(sorted(pair))) for pair in
                zip(vertices, vertices[1:] + vertices[:1])]
        for edge in ring[:4]:
            game.roads[edge] = 0
        hand = bundle([0, 1])
        game.transfer(None, 0, hand)
        game.emit("gain", 0, hand)

        action = Action("road", (ring[4],))
        view = replace(game.view(), scores=(8, 5, 0, 0))
        groups, _ = action_groups(view, -1, -1)
        features = RoadFeatures(view, groups)
        self.assertAlmostEqual(features.details[action][2], 1/15)
        self.assertEqual(features.details[action][3:5], (1.0, 1.0))
        self.assertEqual(features.summary[4], 1.0)

        game.buildings[vertices[2]] = (1, 1)
        blocked_view = replace(game.view(), scores=(8, 5, 0, 0))
        groups, _ = action_groups(blocked_view, -1, -1)
        self.assertEqual(RoadFeatures(blocked_view, groups).details[action][3:5], (0.0, 0.0))

        bot = PpoBot(ActorCritic(trade_features=True, road_features=True), 5, 0)
        bot.observe(blocked_view)
        game.validate(bot.choose(blocked_view))

    def test_opening_features_show_second_placement_grants(self):
        game = Game(9)
        first = game.legal_actions()[0]
        row = opening_details(game.view(), [first])[0]
        self.assertEqual(len(row), OPENING_DETAIL_SIZE)
        self.assertEqual(row[15:20], (0.0,)*5)

        game.buildings[first.args[0]] = (0, 1)
        view = game.view()
        second = next(action for action in view.actions
                      if any(view.board.resources[t] is not None for t in TOUCHES[action.args[0]]))
        row = opening_details(view, [second])[0]
        expected = [0]*5
        for tile in TOUCHES[second.args[0]]:
            resource = view.board.resources[tile]
            if resource is not None:
                expected[resource] += 1
        self.assertEqual(row[15:20], tuple(n/3 for n in expected))
        self.assertTrue(all(combined >= single/2 for single, combined in zip(row[:5], row[5:10])))
        bot = PpoBot(ActorCritic(trade_features=True, road_features=True, opening_features=True), 5, 0)
        game.validate(bot.choose(view))

    def test_batched_inference_preserves_seeded_actions_with_mixed_models(self):
        torch.manual_seed(22)
        model = ActorCritic(trade_features=True, road_features=True, opening_features=True).eval()
        reference = ActorCritic().eval()
        graph = ActorCritic(graph=True, trade_features=True, opening_features=True).eval()
        cases = ((30, (0, 2), model, reference), (31, (1, 3), model, None),
                 (32, (0, 3), model, None), (33, (0, 3), graph, model),
                 (34, (1, 2), graph, None))
        expected = {}
        matches = []
        for seed, seats, candidate, opponent in cases:
            bots = evaluation_bots(candidate, PLANNING_WEIGHTS, opponent, seed, seats)
            expected[seed] = simulate(seed, limit=160, bots=bots, resource_observers=True)
            fresh = evaluation_bots(candidate, PLANNING_WEIGHTS, opponent, seed, seats)
            matches.append((seed, seed, fresh))

        actual = dict(simulate_batch(matches, 2, limit=160))
        self.assertEqual(set(actual), set(expected))
        for seed, (game, actions) in expected.items():
            self.assertEqual(actual[seed].actions, actions)
            self.assertEqual(actual[seed].game.events, game.events)
            self.assertEqual(actual[seed].game.winner, game.winner)

    def test_graph_checkpoint_replays_untrained_decisions_with_spatial_indices(self):
        torch.manual_seed(42)
        model = ActorCritic(graph=True, trade_features=True, road_features=True,
                            opening_features=True, belief_features=True).eval()
        game = Game(30)
        bot = PpoBot(model, 5, 0, record=True)
        for _ in range(2):
            action = bot.choose(game.view())
            game.step(action)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "graph.pt"
            save_checkpoint(model, checkpoint)
            restored = load_checkpoint(checkpoint).eval()
        self.assertTrue(restored.graph)

        samples = bot.samples
        self.assertNotEqual(len(samples[0].details), len(samples[1].details))
        self.assertTrue(all((sample.node_indices > 0).all() for sample in samples))
        with torch.no_grad():
            _, kinds, details, kind, choice = batch_distributions(restored, samples)
            log_probs = kinds.log_prob(kind) + details.log_prob(choice)
        torch.testing.assert_close(log_probs, torch.tensor([sample.log_prob for sample in samples]))
        self.assertEqual(details.probs[1, len(samples[1].details):].count_nonzero(), 0)

    def test_belief_features_use_the_distribution_after_a_hidden_steal(self):
        game = Game(9)
        game.buildings[0] = (0, 1)
        for seat, resources in ((0, [3, 3, 4, 4]), (1, [0, 3, 3, 4, 4, 4])):
            cards = bundle(resources)
            game.transfer(None, seat, cards)
            game.emit("gain", seat, cards)

        game.transfer(1, 2, bundle([4]))
        game.emit("steal", 2, 1)
        game.emit("stolen_resource", 2, 1, 4, viewers=(1, 2))
        view = game.view()
        bot = PpoBot(ActorCritic(belief_features=True), 9, 0)
        bot.observe(view)
        features = opponent_affordability(view, bot.tracker)
        self.assertAlmostEqual(features[1], 1/6)  # A city is affordable if wood was stolen.
        row, no_steal = robber_details(view, [Action("robber", (0, 1)),
                                             Action("robber", (0, None))], bot.tracker)
        self.assertAlmostEqual(sum(row[:5]), 1)
        self.assertAlmostEqual(row[4], 0.5)
        self.assertGreater(row[-1], 0)
        self.assertEqual(no_steal, (0.0,)*6)
        game.validate(bot.choose(view))

    def test_promotion_comparison_uses_paired_seed_differences(self):
        control = {"1": [0, 4, 0], "2": [3, 4, 0]}
        improved = {"1": [1, 4, 0], "2": [4, 4, 0]}
        result = paired_difference(improved, control, 4)
        self.assertEqual(result["gain"], 0.25)
        self.assertEqual(result["ci95"], [0.25, 0.25])
        self.assertTrue(result["clear_gain"])
        uncertain = paired_difference({"1": [2, 4, 0], "2": [2, 4, 0]}, control, 4)
        self.assertFalse(uncertain["clear_gain"])
        self.assertFalse(paired_difference({"1": [1, 3, 0], "2": [4, 4, 0]}, control, 4)["clear_gain"])

    def test_mixed_tournament_matches_opponents_for_each_candidate_seat(self):
        model = ActorCritic(graph=True)
        seed = 35
        for seat in SEATS:
            graph = tournament_candidate(model, seed, seat)
            planning = tournament_candidate(None, seed, seat)
            self.assertEqual(planning.weights, PLANNING_WEIGHTS)
            self.assertIsNotNone(planning.tracker)
            graph_bots = tournament_bots(seed, seat, graph)
            planning_bots = tournament_bots(seed, seat, planning)
            self.assertIs(graph_bots[seat], graph)
            self.assertIs(planning_bots[seat], planning)
            opponents = (index for index in SEATS if index != seat)
            for index, style in zip(opponents, OPPONENTS):
                first, second = graph_bots[index], planning_bots[index]
                self.assertIs(type(first), Bot if style is None else WeightedBot)
                self.assertIs(type(second), type(first))
                self.assertEqual(first.rng.getstate(), second.rng.getstate())
                if style is not None:
                    self.assertEqual(first.weights, style)
                    self.assertEqual(second.weights, style)
                    self.assertIsNone(first.tracker)
                    self.assertIsNone(second.tracker)

    def test_road_rollout_forks_share_initial_randomness_and_keep_trade_memory(self):
        model = ActorCritic(graph=True).eval()
        graph = PpoBot(model, 0, 0)
        source = Simulation(7, [graph, *(Bot(seat) for seat in (1, 2, 3))], resource_observers=True)
        source.game.phase = "main"
        for seat, resource in ((0, 0), (1, 1)):
            cards = bundle([resource])
            source.game.transfer(None, seat, cards)
            source.game.emit("gain", seat, cards)
        graph.observe(source.game.view())
        offer = Action("offer", (1, bundle([0]), bundle([1])))
        left = fork_simulation(source, model, offer, "paired continuation")
        right = fork_simulation(source, model, Action("end"), "paired continuation")
        self.assertEqual(left.game.deck, right.game.deck)
        self.assertEqual(left.game.rng.getstate(), right.game.rng.getstate())
        self.assertEqual(sorted(left.game.deck), sorted(source.game.deck))
        self.assertEqual(left.bots[0].last_offer, source.game.turn)
        self.assertEqual(right.bots[0].last_offer, -1)
        self.assertIs(left.bots[0].model, model)
        self.assertIs(left.observers[0][1].__self__, left.bots[0])
        self.assertIsNone(source.game.offer)
        self.assertEqual(source.actions, [])

    def test_settlement_road_override_only_changes_roads_that_open_a_site(self):
        game = Game(7)
        game.phase = "main"
        settlement, next_vertex = EDGES[0]
        game.buildings[settlement] = (0, 1)
        game.roads[0] = 0
        opening_road = Action("road", (next(edge for edge in INCIDENT[next_vertex] if edge != 0),))
        other_road = Action("road", (next(edge for edge in INCIDENT[settlement] if edge != 0),))
        game.transfer(None, 0, bundle([0, 0, 1]))
        game.transfer(None, 1, bundle([4]))
        offer = Action("offer", (1, bundle([0]), bundle([4])))
        for action in (opening_road, other_road, offer):
            game.validate(action)
        bot = SettlementRoadOverrideBot(ActorCritic(graph=True).eval(), 7, 0)
        view = game.view()
        with patch.object(bot.planner, "choose", return_value=offer):
            self.assertEqual(bot.finish_choice(view, other_road), other_road)
            self.assertEqual(bot.last_offer, -1)
            self.assertEqual(bot.finish_choice(view, opening_road), offer)
        self.assertEqual(bot.last_offer, view.turn)

    def test_strategy_uses_city_output_and_blocked_production(self):
        game = Game(6)
        tile = next(i for i, resource in enumerate(game.board.resources) if resource is not None)
        game.buildings[TILES[tile][0]] = (2, 2)
        free = production(game.board, tuple(game.buildings), None)
        blocked = production(game.board, tuple(game.buildings), tile)
        resource = game.board.resources[tile]
        self.assertAlmostEqual(free[2][resource] - blocked[2][resource],
                               2*(6-abs(7-game.board.numbers[tile]))/36)
        self.assertEqual(free[0], blocked[0])

    def test_strategy_checkpoint_can_choose_an_immediate_win_across_action_types(self):
        game = Game(9)
        game.phase = "main"
        game.buildings[0] = (0, 1)
        cards = bundle([3, 3, 4, 4, 4])
        game.transfer(None, 0, cards)
        game.emit("gain", 0, cards)
        view = replace(game.view(), scores=(9, 5, 5, 6))
        model = ActorCritic(graph=True).eval()
        bot = PpoBot(model, 9, 0)
        bot.observe(view)
        prepared = bot.prepare(view)
        with torch.no_grad():
            embedding, nodes = model.encode(prepared.state)
            plans, features = plan_candidates(bot, view, prepared, embedding, nodes, Action("end"))
        self.assertEqual(plans[0].action, Action("end"))
        self.assertTrue(any(plan.wins_now and plan.action.kind == "city" for plan in plans))
        for plan in plans:
            game.validate(plan.action)
        model.action_reranker = ActionReranker(features.shape[-1])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "strategy.pt"
            save_checkpoint(model, path)
            restored = load_checkpoint(path).eval()
        candidate = evaluation_bot(restored, 9, 0)
        candidate.observe(view)
        self.assertEqual(candidate.choose(view), Action("city", (0,)))

    def test_evolution_update_combines_signed_pairs_without_changing_the_parent(self):
        model = ActorCritic()
        original = {name: weight.clone() for name, weight in model.state_dict().items()}
        scale = 0.125
        plus = [mutate_policy(model, scale, seed).state_dict() for seed in (3, 4)]
        minus = [mutate_policy(model, -scale, seed).state_dict() for seed in (3, 4)]
        updated = update_policy(model, {3: 0.5, 4: -0.25}, scale, 0.125).state_dict()
        for name, base in original.items():
            for positive, negative in zip(plus, minus):
                torch.testing.assert_close((positive[name] + negative[name]) / 2, base)
            expected = base + 0.5 * (plus[0][name] - minus[0][name])
            expected -= 0.25 * (plus[1][name] - minus[1][name])
            torch.testing.assert_close(updated[name], expected)
            self.assertTrue(torch.equal(model.state_dict()[name], base))
        self.assertTrue(torch.equal(updated["value.weight"], original["value.weight"]))
        self.assertFalse(torch.equal(updated["types.weight"], original["types.weight"]))

    def test_tournament_mutations_change_three_weights_and_rotate_all_seats(self):
        model = ActorCritic()
        original = {name: weight.clone() for name, weight in model.state_dict().items()}
        changes = weight_changes(model, 9)
        variant = mutate_weights(model, changes, 4).state_dict()
        self.assertEqual(changes, weight_changes(model, 9))
        self.assertEqual(sum(torch.count_nonzero(variant[name] != weight).item()
                             for name, weight in original.items()), 3)
        for name, weight in model.state_dict().items():
            self.assertTrue(torch.equal(weight, original[name]))
        self.assertTrue(torch.equal(variant["value.weight"], original["value.weight"]))
        lineups = rotated_lineups(12)
        for seat in range(4):
            self.assertEqual({lineup[seat] for lineup in lineups}, set(range(4)))
        self.assertNotEqual(lineups, rotated_lineups(13))

    def test_discard_candidates_are_legal(self):
        game = Game()
        game.phase = "discard"
        game.discards = [1]
        game.transfer(None, 1, bundle([0, 0, 1, 1, 2, 2, 3, 4, 4]))
        choices = list(candidates(game.view(), -1, -1))
        self.assertGreater(len(choices), 1)
        for action in choices:
            game.validate(action)
            self.assertEqual(sum(action.args), 4)

    def test_demonstration_labels_match_the_policy_masks(self):
        teacher = Demonstrator(3, 0)
        game = Game(3)
        view = game.view()
        action = teacher.choose(view)
        game.validate(action)
        decision = teacher.decisions[0]
        self.assertTrue(decision.mask[decision.kind])
        options = [candidate for candidate in candidates(view, -1, -1)
                   if candidate.kind == action.kind]
        self.assertEqual(options[decision.choice], action)

    def test_training_draws_a_snapshot_for_each_neural_opponent(self):
        learner = 2
        agent = PpoBot(ActorCritic(), 0, learner, record=True)
        snapshots = [ActorCritic().eval() for _ in range(4)]
        rng = Mock()
        draw = [snapshots[index] for index in (3, 0, 1)]
        rng.choice.side_effect = draw
        bots, lineup = training_bots(agent, learner, snapshots, 6, rng, self_play=True)
        self.assertIs(bots[learner], agent)
        self.assertEqual([bot.model for seat, bot in enumerate(bots) if seat != learner], draw)
        self.assertEqual(rng.choice.call_count, 3)
        self.assertEqual(lineup, "snapshot + snapshot + snapshot")

    def test_training_reuses_rollout_masks_and_changes_model(self):
        torch.manual_seed(6)
        model = ActorCritic()
        agent = PpoBot(model, 5, 0, record=True)
        game = Game()
        action = agent.choose(game.view())
        game.validate(action)
        sample = agent.samples[0]
        with torch.no_grad():
            embedding = model.encoder(sample.state)
            kind = torch.tensor(sample.kind)
            choice = torch.tensor(sample.choice)
            reconstructed = model.type_distribution(embedding, sample.mask).log_prob(kind)
            reconstructed += model.detail_distribution(embedding, kind, sample.details).log_prob(choice)
        self.assertAlmostEqual(reconstructed.item(), sample.log_prob)
        choices, kl, clip_fraction = policy_change(model, [sample])
        self.assertEqual(choices, 1)
        self.assertAlmostEqual(kl, 0)
        self.assertEqual(clip_fraction, 0)
        self.assertAlmostEqual(episode_advantages([sample], True)[0], 1-sample.value)
        before = model.value.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        ppo_update(model, optimizer, [sample], torch.tensor([1-sample.value]), epochs=1)
        self.assertFalse(torch.equal(model.value.weight, before))


if __name__ == "__main__":
    unittest.main()
