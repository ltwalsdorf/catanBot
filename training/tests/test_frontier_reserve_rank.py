from types import SimpleNamespace
import unittest
from unittest.mock import patch

from board import NEIGHBORS,TOUCHES
import train_frontier_reserve_rank as job


class FrontierReserveTest(unittest.TestCase):
    def test_can_lose_best_but_preserve_a_nonadjacent_fallback(self):
        best=max(range(54),key=lambda p:len(TOUCHES[p]))
        rival=NEIGHBORS[best][0]
        fallback=next(p for p in range(54) if p not in {rival,best,*NEIGHBORS[rival]} and len(TOUCHES[p])==1)
        v=SimpleNamespace(seat=0,hand_sizes=(4,4,0,0),board=SimpleNamespace(numbers=(6,)*19),robber=-1)
        n=SimpleNamespace(buildings=(),roads=())
        stock=((best,fallback),(rival,),(),())
        with patch.object(job.core,"access",side_effect=lambda b,r,j:stock[j]):
            self.assertEqual(job.frontier(v,n)[:3],(15,5,2))
            v.hand_sizes=(4,3,0,0)
            self.assertEqual(job.frontier(v,n)[:3],(15,15,2))

    def test_shared_last_site_is_not_a_reserve(self):
        v=SimpleNamespace(seat=0,hand_sizes=(4,4,0,0),board=SimpleNamespace(numbers=(6,)*19),robber=-1)
        n=SimpleNamespace(buildings=(),roads=())
        with patch.object(job.core,"access",side_effect=lambda b,r,j:(0,) if j<2 else ()):
            self.assertEqual(job.frontier(v,n)[1],0)
