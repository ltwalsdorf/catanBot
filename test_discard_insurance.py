from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_discard_insurance import DiscardInsuranceBot, WinningOfferBot, options, select, steal_risk
from simulator import Action, Game
import train_discard_insurance as tr


class DiscardInsuranceTests(unittest.TestCase):
    def setUp(self):
        g = Game(9101)
        g.phase = "discard"
        g.active = g.turn = 1
        g.discards = [0]
        for i,v in enumerate((19,17,31,26,29,3,40,45)):
            g.buildings[v]=(i % 4, 1 + (i == 4))
        g.players[0].cards[:] = (4,3,1,2,0)
        for p in g.players[1:]:
            p.cards[:] = (1,) * 5
        g.bank[:] = [19-sum(p.cards[i] for p in g.players) for i in range(5)]
        self.view = g.view()
        self.anchor = Action("discard", (1,2,0,2,0))
        self.alternate = Action("discard", (2,1,1,1,0))
        g.validate(self.anchor)
        g.validate(self.alternate)
        self.assertGreater(steal_risk(self.view,mode="targeted"),steal_risk(self.view,mode="uniform"))
        self.bot = DiscardInsuranceBot.__new__(DiscardInsuranceBot)
        self.bot.discard_insurance = ("targeted", 1.6)
        self.bot.last_certificate = self.bot.last_winning_quote = ()

    def test_real_menu_runtime_and_pilot_agree_with_or_without_lock(self):
        for locked in (False, True):
            self.bot.cert_queue = (self.anchor,) if locked else ()
            with patch.object(WinningOfferBot, "choose", return_value=self.anchor):
                self.assertEqual(self.bot.choose(self.view), self.anchor if locked else self.alternate)
            g = SimpleNamespace(winner=None)
            def advance(action):
                self.assertEqual(action, self.anchor)
                g.winner = 0
            sim = SimpleNamespace(game=g, decision=lambda: (self.bot, self.view), advance=advance)
            with patch.object(self.bot, "choose", return_value=self.anchor), \
                 patch.object(tr, "Simulation", return_value=sim), \
                 patch.object(tr.core, "seats_for", return_value=()):
                row = tr.pilot({}, (9101, 0, 0))
            self.assertEqual(row[3]["1.6"], {"untouched" if locked else "joint_only": 1})

    def test_bad_lock_fails_and_cutoff_is_strict(self):
        with self.assertRaises(ValueError):
            options(self.bot, self.view, self.anchor, locked="targeted", mode="uniform")
        with self.assertRaises(TypeError):
            options(self.bot, self.view, self.anchor, "targeted", False)
        self.assertEqual(select(self.anchor, [(self.alternate, 0., .06)], weight=1.)[0], self.anchor)

