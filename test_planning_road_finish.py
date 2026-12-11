import unittest
from dataclasses import replace

from board import INCIDENT,EDGES
from planning_cards import Cards
from planning_road_finish import Finish,RoadFinishBot,placed,read_finish
from planning_snake import Snake
from planning_snake_cards import SnakeCardBot
from planning_v2 import PlanningParameters
from run import Bot,simulate
from simulator import Action,Game,available_road_sites


class RoadFinishTest(unittest.TestCase):
    def bot(self,finish=Finish()):
        return RoadFinishBot(73,0,PlanningParameters(),Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15),finish)

    def test_zero_weights_match_parent_full_game(self):
        def trace(b):
            g,actions=simulate(36005,bots=[b]+[Bot(79+i) for i in range(1,4)],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return g.winner,actions
        self.assertEqual(trace(self.bot()),trace(SnakeCardBot(73,0,PlanningParameters(),
                             Snake(.8,.7,.4,.6,.5,.3),Cards(0,.95,.15))))

    def test_five_connected_roads_captures_immediate_win(self):
        def path(v,prior,edges):
            if len(edges)==5:return edges
            for e in INCIDENT[v]:
                u=EDGES[e][1] if EDGES[e][0]==v else EDGES[e][0]
                if u not in prior:
                    ans=path(u,prior|{u},edges+[e])
                    if ans:return ans
        game=Game(27)
        edges=path(0,{0},[])
        roads=tuple(game.roads)
        for e in edges[:4]:roads=placed(roads,0,e)
        v=replace(game.view(),phase="main",roads=roads,scores=(8,7,7,7),hand=(1,1,0,0,0))
        self.assertIn(edges[4],available_road_sites(v.buildings,roads,0))
        bot=self.bot(Finish(certainty=1))
        self.assertGreaterEqual(bot.road_outcome(v,edges[4],(0,)*5),180)
        self.assertGreater(bot.score(v,Action("road",(edges[4],))),999)

    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            read_finish({"route":0,"race":0,"card":0,"certainty":float('inf'),"contest":0})
