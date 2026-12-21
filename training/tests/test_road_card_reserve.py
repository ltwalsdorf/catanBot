from types import SimpleNamespace
from unittest.mock import patch
import unittest

from board import EDGES,NEIGHBORS,TOUCHES
import train_road_card_reserve as job


class RoadCardReserveTest(unittest.TestCase):
    def test_pips_exclude_current_robber(self):
        tiles=TOUCHES[0]
        nums=[0]*19
        for t in tiles:
            nums[t]=6
        v=SimpleNamespace(board=SimpleNamespace(numbers=nums),robber=tiles[0])
        self.assertEqual(job.pips(v,0),5*(len(tiles)-1))

    def test_rival_neighbor_and_edge_create_separate_exposures(self):
        edge=0
        s=EDGES[edge][0]
        q=NEIGHBORS[s][0]
        v=SimpleNamespace(seat=0,buildings=(),roads=(),board=SimpleNamespace(numbers=[6]*19),robber=-1)
        with patch.object(job.core,"access",side_effect=lambda b,r,j:(q,) if j==1 else ()), \
             patch.object(job,"available_road_sites",side_effect=lambda b,r,j:[edge] if j==2 else []):
            self.assertEqual(job.rival_fragility(v,[edge],{s}),(1,1,0,5*len(TOUCHES[s])))

    def test_preroll_and_other_natural_actions_are_not_replaced(self):
        v=SimpleNamespace(phase="roll")
        self.assertIsNone(job.capture(None,None,v,job.END,0))
        v.phase="main"
        self.assertIsNone(job.capture(None,None,v,job.Action("buy"),0))
