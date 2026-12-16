from types import SimpleNamespace
import unittest
from unittest.mock import patch

from planning_trade_roll_bundle import TradeRollBundleBot, WinningOfferBot, options, select, payouts, value
from simulator import Action, Game
import train_trade_roll_bundle as tr


class TradeRollBundleTests(unittest.TestCase):
    def setUp(self):
        g = Game(8101)
        g.phase = "main"
        g.buildings[26] = g.buildings[42] = (0, 1)
        g.players[0].cards[:] = (2, 3, 4, 4, 4)
        g.bank[:] = [19 - n for n in g.players[0].cards]
        self.view = g.view()
        self.anchor = Action("bank", (4, 0))
        self.alternate = Action("bank", (3, 0))
        self.assertIn(self.anchor, self.view.actions)
        self.assertIn(self.alternate, self.view.actions)
        self.bot = TradeRollBundleBot.__new__(TradeRollBundleBot)
        self.bot.trade_roll_bundle = ("joint", 2.)
        self.bot.last_certificate = self.bot.last_winning_quote = ()
        self.bot.score = lambda v, a: 3. if a == self.anchor else 2.9 if a == self.alternate else 0.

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
                row = tr.pilot({}, (8101, 0, 0))
            self.assertEqual(row[3]["2.0"], {"untouched" if locked else "joint_only": 1})

    def test_bad_lock_fails_and_cutoff_is_strict(self):
        with self.assertRaises(ValueError):
            options(self.bot, self.view, self.anchor, locked="joint", mode="mean")
        with self.assertRaises(TypeError):
            options(self.bot, self.view, self.anchor, "joint", False)
        self.assertEqual(select(self.anchor, [(self.alternate, 0., .06)], weight=1.)[0], self.anchor)

    def test_shortage_and_correlated_rolls(self):
        z = (0, 0, 0, 0, 0)
        rows = [(z,) * 4] * 13
        rows[6] = ((2, 0, 0, 0, 0), (1, 0, 0, 0, 0), z, z)
        rows[8] = ((2, 0, 0, 0, 0), z, z, z)
        self.assertEqual(dict(payouts(rows, (1, 19, 19, 19, 19), 0)),
                         {z: 31, (1, 0, 0, 0, 0): 5})
        split = (((1, 0, 0, 0, 0), 18), ((0, 1, 0, 0, 0), 18))
        joint = (((1, 1, 0, 0, 0), 18), (z, 18))
        goals = (("road", 1.),)
        self.assertEqual(value(z, split, goals, mode="mean"), value(z, joint, goals, mode="mean"))
        self.assertGreater(value(z, joint, goals, mode="joint"), value(z, split, goals, mode="joint"))
