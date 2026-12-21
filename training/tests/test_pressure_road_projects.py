import unittest
from types import SimpleNamespace

from board import Board, EDGES, POINTS
from census_pressure_road_projects import jobs, remedies
from planning_certified_finish import State
from random import Random


class PressureRoadProjectsTests(unittest.TestCase):
    def test_unfunded_site_is_projected_but_blocked_site_is_not(self):
        n=len(POINTS)
        b=[None]*n
        r=[None]*len(EDGES)
        r[0]=0
        a,j=EDGES[0]
        v=SimpleNamespace(seat=0,board=Board.generate(Random(4)))
        s=lambda: State(tuple(b),tuple(r),(0,)*5,(19,)*5,5,None)
        self.assertIn(("settlement",(j,)),[(x.kind,x.args) for x in remedies(v,s())])
        b[a]=(1,1)
        self.assertNotIn(("settlement",(j,)),[(x.kind,x.args) for x in remedies(v,s())])

    def test_independent_boards_and_full_seat_coverage(self):
        a,b=jobs("discovery"),jobs("replication")
        self.assertFalse({x[0] for x in a}&{x[0] for x in b})
        self.assertEqual(len(a),72*4*2)
