from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from simulator import Action
import validate_buy_wait_once as panel


class BuyWaitOncePanelTests(unittest.TestCase):
    def test_shards_have_disjoint_boards_and_balanced_orders(self):
        all_keys=set()
        for i in range(panel.SHARDS):
            ks=panel.keys(i)
            self.assertEqual(len(ks),336)
            self.assertEqual(set(Counter((s,p,o) for s,_,p,o in ks).values()),{7})
            self.assertFalse(all_keys.intersection(ks))
            all_keys.update(ks)
        self.assertEqual(len(all_keys),2016)

    def test_disabled_or_locked_preserves_incumbent_action(self):
        class Bot:
            def choose(self,v):
                return Action("buy")
        sim=SimpleNamespace(decision=lambda:(Bot(),SimpleNamespace(seat=0)))
        with patch.object(panel,"locked",return_value=True), patch.object(panel.probe,"capture") as proposed:
            for enable in (False,True):
                self.assertEqual(panel.choice(sim,0,enable),(Action("buy"),None))
            proposed.assert_not_called()

    def test_alternate_must_be_legal_and_distinct(self):
        class Bot:
            def choose(self,v):
                return Action("end")
        v=SimpleNamespace(seat=1,phase="main",turn=17,actions=(Action("end"),Action("buy")))
        sim=SimpleNamespace(decision=lambda:(Bot(),v))
        with patch.object(panel,"locked",return_value=False), patch.object(
                panel.probe,"capture",return_value={"actions":["end","buy"]}):
            self.assertEqual(panel.choice(sim,1,True),
                             (Action("buy"),dict(actions=["end","buy"],phase="main",turn=17)))
            self.assertEqual(panel.choice(sim,0,True),(Action("end"),None))
            v.actions=(Action("end"),)
            with self.assertRaises(ValueError):
                panel.choice(sim,1,True)
