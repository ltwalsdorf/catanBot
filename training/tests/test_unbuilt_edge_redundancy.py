import unittest
from types import SimpleNamespace
from unittest.mock import patch

import train_unbuilt_edge_redundancy as job


class UnbuiltEdgeRedundancyTest(unittest.TestCase):
    def test_shared_edge_can_break_both_witnesses(self):
        v=SimpleNamespace(seat=0,board=SimpleNamespace(numbers=(6,)),robber=None)
        node=SimpleNamespace(buildings=(),roads=())
        with patch.object(job,"TOUCHES",((0,),)),              patch.object(job,"routes",return_value=((0,((1,2),(1,3))),)):
            self.assertEqual(job.topology(v,node,set()),(1,0,[[0,5,2,None,[1]]]))

    def test_worst_cost_respects_loss_of_shortest_path(self):
        v=SimpleNamespace(seat=0,board=SimpleNamespace(numbers=(6,)),robber=None)
        node=SimpleNamespace(buildings=(),roads=())
        with patch.object(job,"TOUCHES",((0,),)),              patch.object(job,"routes",return_value=((0,((1,),(2,3))),)):
            self.assertEqual(job.topology(v,node,set()),(3,1,[[0,5,1,2,[]]]))
            self.assertEqual(job.topology(v,node,{0}),(0,0,[]))

    def test_immediate_site_needs_no_future_edge(self):
        v=SimpleNamespace(seat=0,board=SimpleNamespace(numbers=(6,)),robber=None)
        node=SimpleNamespace(buildings=(),roads=())
        with patch.object(job,"TOUCHES",((0,),)),              patch.object(job,"routes",return_value=((0,((),)),)):
            self.assertEqual(job.topology(v,node,set()),(5,5,[[0,5,0,0,[]]]))
