from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_state_weights import StateWeightsBot,coefficients,context
from planning_winning_offer import WinningOfferBot
from planning_v2 import PlanningParameters
from simulator import Action
from weighted_bot import PLANNING_WEIGHTS


class StateWeightsTests(unittest.TestCase):
    def test_rejects_bad_schedules(self):
        for x in ([],[[0.]*4]*2,[[float("nan")]*4]*3,[[True]*4]*3,[[.73]*4]*3):
            with self.subTest(x=x),self.assertRaises(ValueError):
                coefficients(x)

    def test_same_public_points_different_resource_supply(self):
        view=SimpleNamespace(board=None,buildings=(),seat=0,scores=(3,4,5,5))
        for rates,dev,mix in (((.31,.33,.35,.37,.05),-1.,-1.),
                              ((.06,.04,.30,.32,.35),1.,1.)):
            with patch("planning_state_weights.production",return_value=(rates,)):
                signal=context(view)
                self.assertEqual(signal[2:],(dev,mix))
                self.assertAlmostEqual(signal[1],-1/3)

    def test_score_only_and_restores_after_error(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None):
            bot=StateWeightsBot(offer=(3,.12),schedule=((.6,0,0,0),(0,0,0,0),(0,0,0,0)))
        bot.weights=PLANNING_WEIGHTS
        bot.policy=PlanningParameters()
        old=(bot.policy,bot.weights)
        calls=[]
        def scored(v,a,l):
            calls.append((bot.policy,bot.weights))
            if len(calls)==5:raise RuntimeError("test")
            return 2
        s=SimpleNamespace(seat=0,scores=(3,4,4,6),offer=None,phase="main")
        with patch.object(WinningOfferBot,"score",side_effect=scored),patch("planning_state_weights.context",return_value=(1.,0,0,0)) as ctx:
            self.assertEqual(bot.score(s,Action("road",(4,))),2)
            self.assertEqual(bot.score(s,Action("road",(7,))),2)
            self.assertGreater(calls[0][0].road_value,old[0].road_value)
            self.assertEqual(calls[0],calls[1]);self.assertEqual(ctx.call_count,1)
            bot.score(s,Action("knight"))
            bot.score(SimpleNamespace(seat=0,scores=(9,),offer=None,phase="main"),Action("buy"))
            self.assertEqual(calls[2:], [old,old])
            with self.assertRaises(RuntimeError):
                bot.score(s,Action("road",(10,)))
        self.assertEqual((bot.policy,bot.weights),old)
        self.assertFalse(bot._schedule_depth)
