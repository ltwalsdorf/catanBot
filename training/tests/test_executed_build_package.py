from random import Random
from types import SimpleNamespace
import unittest

from board import Board,EDGES,POINTS
from simulator import Action
from train_executed_build_package import package


class ExecutedBuildPackageTest(unittest.TestCase):
    def setUp(self):
        board=Board.generate(Random(405))
        board=Board(board.resources,board.numbers,())
        self.bank=Action("bank",(0,4))
        self.end=Action("end")
        self.bot=SimpleNamespace(score=lambda v,m:0)
        self.v=SimpleNamespace(board=board,buildings=((0,1),)+(None,)*(len(POINTS)-1),
                               roads=(None,)*len(EDGES),robber=board.resources.index(None),
                               phase="main",offer=None,scores=(3,4,4,3),seat=0,
                               hand=(4,0,0,2,2),bank=(15,19,19,17,17),road_award=None,
                               actions=(self.bank,self.end))

    def test_funds_and_executes_new_city_from_bank(self):
        a,b,s=package(self.bot,self.v,self.end)
        self.assertEqual((a,b),(self.bank,Action("city",(0,))))
        self.assertEqual(s.hand,(0,0,0,0,0))
        self.assertEqual(s.buildings[0],(0,2))

    def test_keeps_already_funded_point(self):
        self.v.actions+=(Action("city",(0,)),)
        self.assertIsNone(package(self.bot,self.v,self.end))

    def test_cannot_override_a_certified_score(self):
        self.bot.score=lambda v,a:100
        self.assertIsNone(package(self.bot,self.v,self.end))
