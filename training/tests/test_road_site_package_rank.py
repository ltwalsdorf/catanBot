from types import SimpleNamespace
import unittest

import training
import train_road_site_package_rank as t


class RoadSitePackageRankTest(unittest.TestCase):
    def test_no_using_the_road_cards_for_settlement(self):
        a=t.Action("road",(1,))
        v=SimpleNamespace(seat=0,phase="main",offer=None,actions=[a,t.Action("road",(2,))],
                          scores=(3,4,3,3),hand=(1,1,1,1,0))
        self.assertEqual(t.PRICE,(2,2,1,1,0))
        self.assertIsNone(t.menu(None,v,a,10))

    def test_board_count_and_not_menu_count_controls_gate(self):
        def rows(f,start):
            return [dict(seed=start+i,seat=i%4,order=i%6,strict=s,
                         menus=[dict(direction=d) for d in ("alternate-yield","anchor-yield")])
                    for s in (False,True) for i in range(t.FLOOR)]
        data=dict(fit=rows("fit",100),hold=rows("hold",200))
        _,plan=t.schedule(data)
        self.assertEqual([len(plan[k]) for k in ("fit","hold")],[20,20])
        data["hold"].pop()
        self.assertEqual(t.schedule(data)[1],{})
