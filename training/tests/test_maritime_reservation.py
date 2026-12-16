import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import json

from planning_maritime_reservation import ARCH, advantage, policy, configure
from planning_winning_offer import WinningOfferBot
from simulator import COSTS


class MaritimeReservationTests(unittest.TestCase):
    def test_bank_alternative_preserves_recipe(self):
        hand=(0,0,2,2,2)
        take=(0,0,0,2,0)
        stock=(19,)*5
        goals=((COSTS["city"],1.),)
        self.assertAlmostEqual(advantage(hand,4,take,stock,(4,4,2,4,4),goals),1.-1./9)
        self.assertEqual(advantage(hand,4,take,stock,(4,)*5,goals),0.)
        self.assertEqual(advantage(hand,4,take,(19,19,19,19,0),(4,4,2,4,4),goals),0.)
        self.assertEqual(advantage(hand,4,(0,0,0,3,0),stock,(4,4,2,4,4),goals),0.)

    def test_hook_respects_scope_and_certificate_queue(self):
        base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        c={**base,"architecture":ARCH,"maritime_reservation":{"bank":"ports","weight":5.}}
        bot=policy(0,0,c)
        v=SimpleNamespace(phase="main",scores=(8,4,3,5))
        result=((1.,(0,1,1,0,0)),)
        with patch.object(WinningOfferBot,"premium_options",return_value=iter(result)):
            self.assertEqual(tuple(bot.premium_options(v,1,0,None)),result)
        v.scores=(7,4,3,5);bot.reservation_shield=True
        with patch.object(WinningOfferBot,"premium_options",return_value=iter(result)):
            self.assertEqual(tuple(bot.premium_options(v,1,0,None)),result)
        with self.assertRaises(ValueError):configure({"bank":"future","weight":5.})
