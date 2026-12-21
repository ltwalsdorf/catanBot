from types import SimpleNamespace
import unittest

from board import EDGES, INCIDENT, POINTS
from census_road_into_rival_cut import PRICE, possible_points, totals
from planning_certified_finish import State, advance
from planning_economy_beam import access
from simulator import Action


class RoadIntoRivalCutTests(unittest.TestCase):
    def test_exact_two_paid_steps_use_the_whole_recipe(self):
        origin,tip=EDGES[0]
        extension=next(i for i in INCIDENT[tip] if i!=0)
        end=next(i for i in EDGES[extension] if i!=tip)
        buildings=[None]*len(POINTS)
        roads=[None]*len(EDGES)
        buildings[origin]=(0,1)
        roads[0]=0
        start=State(tuple(buildings),tuple(roads),PRICE,(10,)*5,4,None)
        self.assertNotIn(end,access(start.buildings,start.roads,0))
        v=SimpleNamespace(seat=0,board=None)
        one,targets=possible_points(v,start,Action("road",(extension,)))
        self.assertEqual(targets,{end})
        two=advance(one,0,None,Action("settlement",(end,)))
        self.assertEqual(two.buildings[end],(0,1))
        self.assertEqual(two.hand,(0,)*5)
        self.assertEqual(two.points,5)

    def test_board_coverage_not_duplicate_seats(self):
        rows=[dict(seed=1,strict=False,funnel={"actual_cut":1},
                   menus={"trail":{"first_move_diff":s==0}}) for s in range(4)]
        x=totals(rows)["0"]
        self.assertEqual(x["qualifying_games"],4)
        self.assertEqual(x["qualifying_boards"],1)
        self.assertEqual(x["distinct_first_boards"],1)
