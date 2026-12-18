from types import SimpleNamespace
import unittest
from unittest.mock import patch

import training
from board import EDGES, POINTS, TILES
import train_settlement_road_cut_rank as t


class SettlementRoadCutTest(unittest.TestCase):
    def setUp(self):
        path=TILES[0]
        self.roads=[None]*len(EDGES)
        for a,b in zip(path,path[1:]):
            self.roads[EDGES.index(tuple(sorted((a,b))))]=1
        self.site=path[2]
        self.plain=next(i for i in range(len(POINTS)) if i not in path)
        self.buildings=[None]*len(POINTS)
        self.v=SimpleNamespace(seat=0,roads=tuple(self.roads),buildings=tuple(self.buildings),road_award=1)

    def test_middle_settlement_removes_incumbent_award(self):
        self.buildings[self.site]=(0,1)
        effect=t.cut_effect(self.v,tuple(self.buildings),[0,5,0,0],self.site)
        self.assertEqual(effect,(1,True,None,[0,2,0,0]))

    def test_plain_site_does_not_cut_any_road(self):
        self.buildings[self.plain]=(0,1)
        effect=t.cut_effect(self.v,tuple(self.buildings),[0,5,0,0],self.plain)
        self.assertEqual(effect,(None,False,1,[0,0,0,0]))

    def test_legal_certified_win_is_not_edited(self):
        a,b=[t.Action("settlement",(j,)) for j in (self.plain,self.site)]
        self.v.actions=[a,b]
        self.v.scores=(8,7,6,6)
        self.v.phase="main"
        self.v.offer=None
        with patch.object(t,"certificate",return_value=(a,)):
            self.assertIsNone(t.menu(None,self.v,a,20))

    def test_undersupported_regime_cannot_open_labels(self):
        def rows(start):
            return [dict(seed=start+i,seat=i%4,order=i%6,strict=s,
                         menus=[dict(key="award",direction="plain>cut")])
                    for s in (False,True) for i in range(10)]
        _,plan=t.schedule(dict(fit=rows(100),hold=rows(200)))
        self.assertEqual([len(plan[k]) for k in ("fit","hold")],[20,20])
        self.assertEqual(t.schedule(dict(fit=rows(100),hold=rows(200)[:-3]))[1],{})
