import unittest
from dataclasses import replace

from board import EDGES, INCIDENT
from planning_cards import Cards
from planning_counteroffer import Counteroffer, CounterofferBot
from planning_road_defense import RoadDefense, RoadDefenseBot, counts, cut, read_defense
from planning_snake import Snake
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Game


def route(at,n,used=()):
    used=used or (at,)
    if not n:
        return used,()
    for e in INCIDENT[at]:
        other=next(v for v in EDGES[e] if v!=at)
        if other not in used and (answer:=route(other,n-1,used+(other,))):
            return answer[0],(e,*answer[1])
    return None


class RoadDefenseTest(unittest.TestCase):
    def setUp(self):
        self.base=(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),Counteroffer(2,.3,.1,0))

    def test_cut_changes_opponent_road_only(self):
        g=Game(17)
        vertices,edges=route(0,6)
        at=vertices[3]
        for e in edges:
            g.roads[e]=1
        roads=tuple(g.roads)
        bs=tuple(g.buildings)
        before=counts(bs,roads)
        self.assertEqual(before,(0,6,0,0))
        self.assertEqual(cut(bs,roads,0,at,before),(0,3,0,0))
        self.assertEqual(cut(bs,roads,0,vertices[0],before),before)

    def test_blockade_scores_against_leader(self):
        g=Game(32)
        g.phase="main"
        vertices,edges=route(0,6)
        for e in edges:g.roads[e]=1
        g.road_award=1
        v=replace(g.view(),scores=(6,9,7,6))
        b=RoadDefenseBot(*self.base,RoadDefense(2,1,1,1,1))
        val,win=b.blockade(v,vertices[3],counts(v.buildings,v.roads))
        self.assertGreater(val,3)
        self.assertFalse(win)

    def test_zero_stays_counteroffer(self):
        def trace(bot):
            game,actions=simulate(63093,bots=[bot,*[Bot(90+s) for s in range(3)]],resource_observers=True)
            self.assertIsNotNone(game.winner)
            return actions
        self.assertEqual(trace(RoadDefenseBot(*self.base,RoadDefense(0,0,0,0,1))),trace(CounterofferBot(*self.base)))

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            read_defense(dict(denial=1,race=2,setup=2,territory=3,readiness=-1))
