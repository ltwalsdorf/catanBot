from importlib.util import find_spec
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("PPO tests require the optional PyTorch dependency")

import torch

from ppo_policy import ActorCritic, PpoBot, action_groups, candidates
from ppo_trade import TradeFeatures
from simulator import Action, Game, bundle
from train_ppo import Demonstrator, episode_advantages, ppo_update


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
        self.assertAlmostEqual(episode_advantages([sample], True)[0], 1-sample.value)
        before = model.value.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        ppo_update(model, optimizer, [sample], torch.tensor([1-sample.value]), epochs=1)
        self.assertFalse(torch.equal(model.value.weight, before))


if __name__ == "__main__":
    unittest.main()
