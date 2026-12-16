import unittest
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from simulator import Game, Event
from planning_replenishment import ARCH, configure, roll_income, shadow_prices, policy


class ReplenishmentTests(unittest.TestCase):
    def test_public_production_only(self):
        e=Event("gain",(1,(2,0,1,0,0)))
        self.assertIsNone(roll_income((e,)))
        rows=roll_income((Event("roll",(3,6)),e,Event("gain",(1,(0,1,0,0,0)))))
        self.assertEqual(rows[1],(2,1,1,0,0))
        self.assertEqual(rows[0],(0,)*5)
        self.assertEqual(roll_income((Event("roll",(3,7)),)),((0,)*5,)*4)

    def test_structural_and_shuffled_controls(self):
        v=Game(1759).view()
        rows=[((0,0,0,0,0),(1,0,0,0,0),(0,0,0,0,0),(0,0,0,0,0))]*12
        p=shadow_prices(v,rows,"observed")
        s=shadow_prices(v,rows,"shuffled")
        z=shadow_prices(v,rows,"structure")
        self.assertLess(p[1][0],z[1][0])
        self.assertEqual(p[1],s[0])
        self.assertEqual(p[0],z[0])
        self.assertAlmostEqual(sum(p[1]),0.)

    def test_value_applied_once_and_bank_unchanged(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        params=dict(scale=.58,opponent=.74,mode="observed")
        old=policy(30,0,cfg)
        bot=policy(30,0,{**cfg,"architecture":ARCH,"replenishment":params})
        v=replace(Game(175).view(),phase="main",hand=(2,0,0,0,0))
        g=(1,0,0,0,0);t=(0,0,1,0,0)
        with patch.object(bot,"adjustment",return_value=.16) as mocked:
            self.assertAlmostEqual(bot.own_value(v,1,g,t)-old.own_value(v,1,g,t),.16)
            self.assertEqual(mocked.call_count,1)
        self.assertEqual(bot.exchange_value(v,None,g,t),old.exchange_value(v,None,g,t))
        self.assertTrue(all(not row for row in [roll_income(())]))

    def test_bad_checkpoint(self):
        for s,t,m in ((False,1,"observed"),(.5,float("nan"),"structural"),(.5,1,"bad")):
            with self.assertRaises(ValueError):
                configure(dict(scale=s,opponent=t,mode=m))
