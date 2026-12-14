from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_contest_clock import ContestClockBot,configure,payouts,probabilities
from planning_winning_offer import WinningOfferBot
from simulator import Action

class ContestClockTests(TestCase):
    def test_joint_affordability_is_not_product_of_marginals(self):
        c=(1,1,0,0,0); rolls=(((0,)*5,1.),)
        a,b=probabilities({(1,1,0,0,0):.5,(0,0,0,0,2):.5},rolls,c)
        self.assertEqual((a,b),(.5,.25))
        a,b=probabilities({(1,0,0,0,0):.5,(0,1,0,0,0):.5},rolls,c)
        self.assertEqual((a,b),(0.,.25))

    def test_roll_distribution_caps_at_needed_resources(self):
        r=((.5,(1,0,0,0,0)),(.5,(0,1,0,0,0)))
        z=dict(payouts(r,2,(1,1,0,0,0)))
        self.assertEqual(z,{(1,0,0,0,0):.25,(1,1,0,0,0):.5,(0,1,0,0,0):.25})

    def test_certificate_is_not_scored_by_contest_policy(self):
        a=Action("road",(1,));bot=ContestClockBot.__new__(ContestClockBot)
        bot.contest_turn=None;bot.cert_queue=(a,);bot.cert_turn=24
        v=SimpleNamespace(turn=24,actions=(a,))
        with patch.object(WinningOfferBot,"choose",return_value=a),patch("planning_contest_clock.options") as menu:
            self.assertEqual(bot.choose(v),a)
            menu.assert_not_called()

    def test_bad_configuration(self):
        with self.assertRaises(ValueError):configure(dict(joint=True,scale=float("inf"),floor=.04))
