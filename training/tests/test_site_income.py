from dataclasses import replace
from types import SimpleNamespace
import unittest

from planning_site_income import FEATURES,forecast,menu,configure
from simulator import Game,Action,COSTS,bundle


class SiteIncomeTests(unittest.TestCase):
    def test_paired_sites_uses_same_action_and_features_align(self):
        g=Game(127)
        g.buildings[0]=(0,1)
        g.buildings[4]=(0,1)
        a,b=Action("city",(0,)),Action("city",(4,))
        v=replace(g.view(),turn=12,phase="main",scores=(4,4,4,4),hand=COSTS["city"],
                  actions=(a,b,Action("end")))
        bot=SimpleNamespace(score=lambda *a:1.)
        rows=menu(bot,v,a)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][0],b)
        self.assertEqual(len(rows[0][1]),len(FEATURES))
        self.assertEqual(menu(bot,v,Action("end")),())
        self.assertEqual(menu(bot,replace(v,phase="roll"),a),())

    def test_correlated_wheat_and_ore_reaches_city_more_reliably(self):
        grain=bundle([3,3])
        ore=bundle([4,4,4])
        zero=bundle([])
        both=bundle([3,3,4,4,4])
        together=forecast(((zero,30),(both,6)),zero,True,False,False)
        separate=forecast(((zero,24),(grain,6),(ore,6)),zero,True,False,False)
        self.assertGreater(together[0],separate[0])
        self.assertLessEqual(together[0],together[1])

    def test_configuration_rejects_bad_shape(self):
        p={"early_weights":[0.]*len(FEATURES),"win_weights":[0.]*len(FEATURES),
           "mix":.5,"floor":.3,"stage":"all"}
        self.assertEqual(configure(p),p)
        with self.assertRaises(ValueError):configure({**p,"win_weights":[]})

    def test_equal_average_income_can_favor_opposite_choices(self):
        zero=bundle([])
        ore=bundle([4])
        grain=bundle([3])
        both=bundle([3,4])
        starting=bundle([3,4,4])
        bundled=forecast(((zero,31),(both,5)),starting,True,False,False)
        split=forecast(((zero,26),(grain,5),(ore,5)),starting,True,False,False)
        self.assertAlmostEqual(bundled[0],1-(31/36)**4)
        self.assertAlmostEqual(split[0],1-2*(31/36)**4+(26/36)**4)
        self.assertGreater(bundled[0],split[0])
        self.assertGreater(bundled[6],split[6])   # More four-roll droughts, too.
