import json
from pathlib import Path
from unittest import TestCase

import train_factorial_strategy_league as lab


class FactorialStrategyLeagueTest(TestCase):
    def test_profiles_are_unique_and_keep_winning_certificates(self):
        base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_bytes())
        configs=lab.population(base)
        self.assertEqual(len({json.dumps(x,sort_keys=True) for x in configs.values()}),5)
        for name,c in configs.items():
            self.assertEqual(c["winning_offer"],base["winning_offer"])
            self.assertEqual(c["commit_finish"],base["commit_finish"])
            self.assertEqual(c["architecture"],base["architecture"])
            lab.policy(1,0,c)

    def test_one_lineup_regression_cannot_hide_in_pooled_wins(self):
        def panel(wins):
            return dict(incumbent=dict(wins=20,unfinished=0),candidate=dict(wins=wins,unfinished=0))
        fits=dict(fit_strong=panel(27),fit_strict=panel(19),fit_offer=panel(21))
        self.assertFalse(lab.rank(fits)["candidate"]["eligible"])
        fits["fit_strict"]=panel(20)
        self.assertTrue(lab.rank(fits)["candidate"]["eligible"])

    def test_release_screen_needs_both_regimes_and_complete_games(self):
        def panel(gain,n):
            return dict(summary={"candidate":{"unfinished":n}},paired={"gain":gain})
        self.assertTrue(lab.screen_pass(panel(.02,0),panel(0,0)))
        self.assertFalse(lab.screen_pass(panel(.02,0),panel(-.01,0)))
        self.assertFalse(lab.screen_pass(panel(.02,0),panel(.02,1)))
