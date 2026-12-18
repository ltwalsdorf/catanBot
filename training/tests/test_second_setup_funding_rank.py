from types import SimpleNamespace
import unittest

import training
import train_second_setup_funding_rank as t


class SecondSetupFundingRankTest(unittest.TestCase):
    def test_combined_project_spends_road_and_settlement_resources(self):
        self.assertEqual(t.requirement(1),(2,2,1,1,0))
        self.assertEqual(t.requirement(2),(3,3,1,1,0))

    def test_one_shared_payout_cannot_pay_twice(self):
        v=SimpleNamespace(hand=(1,1,1,0,0))
        claims=((5,(0,0,0,1,0),None),(4,(1,1,0,1,0),None),(27,(0,0,0,0,0),None))
        road,project,debt=t.funding(v,claims,1)
        self.assertEqual(road,1.)
        self.assertEqual(project,4/36)
        self.assertEqual(debt,3)

    def test_first_settlement_excluded(self):
        a=t.Action("road",(0,))
        v=SimpleNamespace(phase="setup_road",seat=0,buildings=((0,1),))
        self.assertIsNone(t.menu(None,v,a,1))

    def test_no_labels_without_distinct_boards_in_each_regime(self):
        def rows(start):
            return [dict(seed=start+i,seat=i%4,order=i%6,strict=s,
                         menus=[dict(key="draft-complete",direction="alternative-funds")])
                    for s in (False,True) for i in range(22)]
        _,p=t.schedule(dict(fit=rows(100),hold=rows(200)))
        self.assertEqual([len(p[k]) for k in ("fit","hold")],[44,44])
        self.assertEqual(t.schedule(dict(fit=rows(100),hold=rows(200)[:-7]))[1],{})
