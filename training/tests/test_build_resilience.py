from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from board import Board
from planning_build_resilience import BuildResilienceBot, WinningOfferBot, options, select
from simulator import Action, COSTS, Game
import train_build_resilience as tr


class BuildResilienceTests(unittest.TestCase):
    def setUp(self):
        g = Game(board=Board.generate(Random(198901)))
        g.phase = "main"
        g.buildings[0] = g.buildings[8] = (0, 1)
        g.players[0].cards[:] = COSTS["city"]
        self.view = g.view()
        self.anchor = Action("city", (0,))
        self.alternate = Action("city", (8,))
        self.assertIn(self.anchor, self.view.actions)
        self.assertIn(self.alternate, self.view.actions)
        self.bot = BuildResilienceBot.__new__(BuildResilienceBot)
        self.bot.build_resilience = ("targeted", 2.2)
        self.bot.last_certificate = self.bot.last_winning_quote = ()
        self.bot.score = lambda v, a: 5 if a == self.anchor else 4.5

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
                row = tr.pilot({}, (198901, 0, 0))
            self.assertEqual(row[3]["2.2"], {"untouched" if locked else "joint_only": 1})

    def test_bad_lock_fails_and_cutoff_is_strict(self):
        with self.assertRaises(ValueError):
            options(self.bot, self.view, self.anchor, locked="targeted", mode="uniform")
        with self.assertRaises(TypeError):
            options(self.bot, self.view, self.anchor, "targeted", False)
        self.assertEqual(select(self.anchor, [(self.alternate, 0., .06)], weight=1.)[0], self.anchor)
