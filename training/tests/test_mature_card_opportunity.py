import unittest
from unittest.mock import Mock

import training
import train_mature_card_opportunity as t


class MatureCardOpportunityTest(unittest.TestCase):
    def test_never_extracts_pre_roll_or_pending_offer(self):
        x=Mock()
        x.phase="roll"
        self.assertIsNone(t.menu(None,x,None,0))
        x.phase="main"
        self.assertIsNone(t.menu(None,x,None,0))

    def test_balances_directions_and_rejects_single_card_family(self):
        def rows(start,cards):
            return [dict(seed=start+i,seat=i%4,order=i%6,strict=s,
                         menus=[dict(key=d,card=k) for d in t.DIRS for k in cards])
                    for s in (False,True) for i in range(36)]
        _,a=t.schedule(dict(fit=rows(100,t.DEV),hold=rows(200,t.DEV)))
        self.assertEqual([len(a[k]) for k in ("fit","hold")],[64,48])
        for fold,selected in a.items():
            self.assertEqual(len({(r["seed"],r["seat"],r["strict"]) for r in selected}),len(selected))
        self.assertEqual(t.schedule(dict(fit=rows(100,("knight",)),hold=rows(200,t.DEV)))[1],{})

    def test_same_tape_selection_can_overstate_repeatable_wins(self):
        from audit_mature_card_opportunity import repeatability
        result=repeatability([dict(seed=10,strict=False,position=dict(key=t.DIRS[0],outcomes=[
            [[0,30],[1,30]],[[0,30],[1,30]],[[1,31],[0,31]],[[1,31],[0,31]]]))])[t.DIRS[0]+"/False"]
        self.assertEqual(result["same_half_gain"],2)
        self.assertEqual(result["opposite_half_gain"],-2)
        self.assertEqual(result["boards"],1)
