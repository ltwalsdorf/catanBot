import unittest

from planning_snake import Snake,SnakePlanningBot,board_features,legal_mask,project,read_snake
from planning_v2 import LearnedPlanningBot,PlanningParameters
from run import Bot,simulate
from simulator import Game


class StartingDraftTest(unittest.TestCase):
    def test_projection_removes_conflicting_intersections(self):
        g=Game(430)
        mask=legal_mask(g.buildings)
        board=board_features(g.board)
        projected,actions=project(board,mask,[None]*4,(1,2,3,3,2,1),0)
        self.assertEqual(tuple(s for s,v in actions),(1,2,3,3,2,1))
        for s,v in actions:
            self.assertTrue(g.site_open(v))
            g.buildings[v]=(s,1)
        self.assertEqual(projected,legal_mask(g.buildings))

    def test_incumbent_parity_when_inactive_and_complete_game(self):
        p=PlanningParameters()
        def run(b):
            g,a=simulate(2105,bots=[b]+[Bot(99+i) for i in range(1,4)],resource_observers=True)
            self.assertIsNotNone(g.winner)
            return g.winner,a
        self.assertEqual(run(SnakePlanningBot(19,0,p,Snake())),run(LearnedPlanningBot(19,0,p)))
        self.assertTrue(run(SnakePlanningBot(19,0,p,Snake(1.3,.8,.4,.6,.7,.5)))[1])

    def test_reject_bad_weights(self):
        with self.assertRaises(ValueError):
            read_snake({"forecast":5,"synergy":0,"road":0,"city":0,"port":0,"floor":0})
