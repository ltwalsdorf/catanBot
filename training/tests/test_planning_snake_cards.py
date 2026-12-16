import unittest
from dataclasses import asdict
from unittest.mock import patch

from planning_cards import Cards
from planning_snake import Snake, SnakePlanningBot
from planning_snake_cards import SnakeCardBot, policy
from planning_v2 import PlanningParameters
from run import Bot, simulate
import train_snake_cards as runner


class FullChampionTest(unittest.TestCase):
    def setUp(self):
        self.base=PlanningParameters()
        self.snake=Snake(1.3,.8,.4,.6,.7,.5)
        self.cfg={"architecture":"planning-snake-v1","parameters":asdict(self.base),"snake":asdict(self.snake)}
        self.challenger={**self.cfg,"architecture":"planning-snake-cards-v1","cards":asdict(Cards(1.1,.7,.4))}

    def test_mirror_seats_use_full_champion(self):
        with patch.object(runner,"_INCUMBENT",self.cfg):
            seats=runner.seats_for(self.challenger,73,2,("incumbent",)*3)
        for i,p in enumerate(seats):
            self.assertEqual(type(p),SnakeCardBot if i==2 else SnakePlanningBot)
            self.assertEqual(p.lookahead,self.snake)

    def test_strong_lineup_includes_full_champion(self):
        with patch.object(runner,"_INCUMBENT",self.cfg), patch.object(runner.standard,"bot",side_effect=lambda k,s,i:k):
            seats=runner.seats_for(self.cfg,73,0,("graph","incumbent","frozen"))
        self.assertEqual(type(seats[0]),SnakePlanningBot)
        self.assertEqual(type(seats[2]),SnakePlanningBot)
        self.assertEqual((seats[1],seats[3]),("graph","frozen"))

    def test_zero_cards_matches_full_game(self):
        c={**self.challenger,"cards":asdict(Cards())}
        def run(config):
            game,actions=simulate(347, bots=[policy(73,0,config)]+[Bot(77+i) for i in range(1,4)], resource_observers=True)
            self.assertIsNotNone(game.winner)
            return game.winner,actions
        self.assertEqual(run(c),run(self.cfg))
