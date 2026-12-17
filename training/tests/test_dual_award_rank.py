import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from board import POINTS,EDGES,INCIDENT
from simulator import Action,available_road_sites,longest_road
from train_dual_award_rank import NAMES,eligible,fit,menu,road_distance,target


class DualAwardTests(unittest.TestCase):
    def setUp(self):
        self.empty=(None,)*len(POINTS)
        self.chain=[]
        def path(vertex,seen):
            if len(self.chain)==5:
                return True
            for edge in INCIDENT[vertex]:
                other=next(v for v in EDGES[edge] if v!=vertex)
                if other not in seen:
                    self.chain.append(edge)
                    if path(other,seen|{other}):
                        return True
                    self.chain.pop()
            return False
        self.assertTrue(path(0,{0}))
        self.roads=tuple(0 if i in self.chain[:3] else None for i in range(len(EDGES)))
        self.road=Action("road",(self.chain[3],))
        self.buy=Action("buy")
        self.v=SimpleNamespace(seat=0,roads=self.roads,buildings=self.empty,
            knights_played=(1,2,0,0),development=(("knight",10),),development_remaining=6,
            phase="main",offer=None,actions=(self.road,self.buy),scores=(4,6,6,5),
            army_award=None,road_award=None)

    def test_reachable_requires_paid_road_and_second_legal_edge(self):
        self.assertEqual(longest_road(self.empty,self.roads,0),3)
        self.assertIn(self.chain[3],available_road_sites(self.empty,self.roads,0))
        self.assertEqual(road_distance(self.empty,self.roads,0,self.chain[3],5),2)
        self.assertIsNone(road_distance(self.empty,self.roads,0,self.chain[3],6))

    def test_opponent_settlement_blocks_road(self):
        junction=set(EDGES[self.chain[2]])&set(EDGES[self.chain[3]])
        self.assertEqual(len(junction),1)
        occupied=list(self.empty)
        occupied[junction.pop()]=(1,1)
        self.assertNotIn(self.chain[3],available_road_sites(tuple(occupied),self.roads,0))

    def test_buy_must_contribute_unknown_knight_and_be_legal(self):
        self.assertEqual(menu(self.v)[1],{self.road:2})
        self.assertTrue(eligible(self.v,self.buy))
        self.v.development_remaining=0
        self.assertIsNone(menu(self.v))
        self.v.development_remaining=6
        self.v.development=(("knight",10),("knight",11))
        self.assertIsNone(menu(self.v))
        self.v.development=(("knight",10),)
        self.v.actions=(self.road,)
        self.assertIsNone(menu(self.v))
        self.assertFalse(eligible(self.v,self.buy))

    def test_does_not_compete_with_award_already_held_or_closeout(self):
        for field,value in (("road_award",0),("army_award",0),("scores",(4,9,6,5))):
            with self.subTest(field=field),patch.object(self.v,field,value):
                self.assertFalse(eligible(self.v,self.road))

    def test_rival_ties_require_overtaking_and_empty_fit_uses_right_schema(self):
        self.assertEqual(target((3,5,8,4),0,5),9)
        self.assertEqual(len(fit([])["weights"]),len(NAMES)+1)
