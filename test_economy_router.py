from types import SimpleNamespace
from unittest.mock import patch
import unittest
from planning_economy_router import EconomyRouterBot,profile,ROLES
from planning_v2 import PlanningParameters
from planning_winning_offer import WinningOfferBot
from weighted_bot import PLANNING_WEIGHTS

class EconomyRouterTests(unittest.TestCase):
    def test_profile_depends_on_starting_production_not_hand_or_robber(self):
        v=SimpleNamespace(board=None,buildings=(),seat=0)
        for rates,label in (((2,6,0,0,8),"thin"),((5,6,3,3,3),"road"),
                            ((3,4,4,6,7),"city"),((5,3,4,5,4),"balanced")):
            with self.subTest(label=label),patch("planning_economy_router.production",return_value=(tuple(x/36 for x in rates),)) as model:
                self.assertEqual(profile(v),label)
                model.assert_called_once_with(v.board,v.buildings,None)

    def test_keeps_setup_exact_and_does_not_reenter_specialization(self):
        root=PlanningParameters()
        wide=PlanningParameters(production=2.4)
        def init(bot,*_,**__):
            bot.policy=root
            bot.weights=PLANNING_WEIGHTS
        with patch.object(WinningOfferBot,"__init__",init):
            bot=EconomyRouterBot(offer=(3,.12),router=({"breadth":wide},{r:"breadth" for r in ROLES},8))
        with patch.object(WinningOfferBot,"choose",lambda self,v:self.policy),patch("planning_economy_router.profile",return_value="city") as tag:
            self.assertEqual(bot.choose(SimpleNamespace(phase="setup_road")),root)
            self.assertIsNone(bot.start_role)
            v=SimpleNamespace(phase="roll",scores=(2,2,2,2))
            self.assertEqual(bot.choose(v),wide)
            self.assertEqual(bot.start_role,"city")
            self.assertEqual(bot.choose(SimpleNamespace(phase="main",scores=(3,8,4,2))),root)
            self.assertEqual(bot.choose(v),root)
            tag.assert_called_once()
            self.assertEqual(bot.policy,root)
