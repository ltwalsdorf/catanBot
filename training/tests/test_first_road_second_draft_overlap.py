import unittest
from types import SimpleNamespace
from unittest.mock import patch

from board import NEIGHBORS, POINTS
from simulator import Action
from train_first_road_second_draft_overlap import diversify, frontier, site_value, vector


class FirstRoadSecondDraftTests(unittest.TestCase):
    def test_draft_scenarios_respect_existing_placement_distance(self):
        node=0
        b=tuple((0,1) if i==node else None for i in range(len(POINTS)))
        p=[((i,0,0,0,0),None,None) for i in range(len(POINTS))]
        x=diversify(SimpleNamespace(buildings=b),p,p[node][0],node)
        self.assertEqual(len(x),5)
        self.assertFalse(set(x)&{node,*NEIGHBORS[node]})
        self.assertEqual(x,sorted(x,reverse=True))

    def test_hypothetical_draft_removes_adjacent_unbuilt_target(self):
        v=SimpleNamespace(buildings=(),roads=(),seat=0)
        site=NEIGHBORS[0][0]
        p=[((6,0,0,0,0),None,None) for _ in POINTS]
        with patch("train_first_road_second_draft_overlap.road_expansion_sites",return_value=((site,1),)):
            nominal,stress=frontier(v,Action("road",(0,)),p,(0,)*5,[0])
        self.assertEqual(nominal,[.25,.125,.25])
        self.assertEqual(stress,[0.,0.,1.])

    def test_redundant_production_is_discounted_in_overlap_ablation(self):
        self.assertEqual(site_value((4,0,0,0,0),(4,4,0,0,0)),6.)
        p=dict(x=[1],geometry=[2],overlap=[3])
        self.assertEqual(vector(p,"geometry"),[1,2])
        self.assertEqual(vector(p,"overlap"),[1,2,3])
