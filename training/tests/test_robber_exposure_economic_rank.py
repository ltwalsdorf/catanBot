import unittest
from dataclasses import dataclass
from types import SimpleNamespace

from board import EDGES, POINTS, TILES
from planning_certified_finish import State
from simulator import Action
from train_robber_exposure_economic_rank import affordability, project, vector


@dataclass
class View:
    seat: int
    board: object
    robber: int


class RobberExposureEconomicTests(unittest.TestCase):
    def test_worst_robber_can_remove_a_funding_roll(self):
        corner=TILES[0][0]
        buildings=tuple((0,1) if i==corner else None for i in range(len(POINTS)))
        board=SimpleNamespace(numbers=(6,)+(0,)*(len(TILES)-1),resources=(4,)*len(TILES))
        v=View(0,board,-1)
        node=State(buildings,(None,)*len(EDGES),(0,0,0,2,2),(19,)*5,3,None)
        self.assertEqual(affordability(v,node),[5,0,5])
        self.assertEqual(project(v,node,Action("end")),([5,0,5],[5,0,5]))
        self.assertEqual(project(View(0,board,0),node,Action("end")),([0,0,0],[0,0,0]))

    def test_finite_bank_blocks_nominal_funding(self):
        corner=TILES[0][0]
        b=tuple((0,1) if i==corner else None for i in range(len(POINTS)))
        v=View(0,SimpleNamespace(numbers=(6,)+(0,)*(len(TILES)-1),resources=(4,)*len(TILES)),-1)
        node=State(b,(None,)*len(EDGES),(0,0,0,2,2),(19,19,19,19,0),3,None)
        self.assertEqual(affordability(v,node),[0,0,0])

    def test_control_retains_nominal_features_but_not_stress(self):
        p=dict(x=[2],nominal=[3],stress=[4])
        self.assertEqual(vector(p,"plain"),[2])
        self.assertEqual(vector(p,"nominal"),[2,3])
        self.assertEqual(vector(p,"stress"),[2,3,4])
