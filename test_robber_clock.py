from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_robber_clock import RobberClock,RobberClockBot,access,configure
from planning_winning_offer import WinningOfferBot
from simulator import Action,Event,bundle


class RobberClockTests(unittest.TestCase):
    def test_one_roll_delay_matters_for_build_funding(self):
        hand=bundle([3,4,4])
        empty=bundle([])
        complete=bundle([3,4])
        open_=((empty,31),(complete,5))
        blocked=((empty,36),)
        self.assertEqual(access(open_,0,hand,("city",),False),(0.,0.))
        self.assertAlmostEqual(access(open_,1,hand,("city",),False)[0],5/36)
        self.assertAlmostEqual(access(open_,4,hand,("city",),False)[0],1-(31/36)**4)
        self.assertEqual(access(blocked,4,hand,("city",),False),(0.,0.))

    def test_roll_phase_latches_without_any_private_history(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None),patch.object(WinningOfferBot,"observe"):
            bot=RobberClockBot(offer=(3,.12),clock=RobberClock(2.,2.,.4,1.,.1,5))
            bot.observe(SimpleNamespace(events=(Event("turn",(3,)),)))
            self.assertTrue(bot.robber_pre_roll)
            bot.observe(SimpleNamespace(events=(Event("roll",(3,7)),)))
            self.assertFalse(bot.robber_pre_roll)

    def test_protected_robber_choice_is_not_reranked(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None),patch.object(WinningOfferBot,"choose") as base,patch("planning_robber_clock.placement_options") as ranks:
            a=Action("robber",(3,None))
            bot=RobberClockBot(offer=(3,.12),clock=RobberClock(2.,2.,.4,1.,.1,5))
            bot.cert_queue=(a,);bot.cert_turn=12
            base.return_value=a
            self.assertEqual(bot.choose(SimpleNamespace(phase="robber",seat=0,turn=12,actions=(a,),offer=None)),a)
            ranks.assert_not_called()
            with self.assertRaises(ValueError):configure(vars(RobberClock(2.,2.,.4,1.,.1,2)))
