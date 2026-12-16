from types import SimpleNamespace
import unittest
from unittest.mock import patch

from board import Board, EDGES, NEIGHBORS, POINTS, settlement_site_open
from planning_frontier_denial import capacity, frontier, menu, read
from simulator import Action, available_road_sites


class FrontierDenialTests(unittest.TestCase):
    def test_frontier_matches_bruteforce_one_road_and_distance_rules(self):
        roads=(1,)+(None,)*(len(EDGES)-1)
        empty=(None,)*len(POINTS)
        partial=dict(frontier(empty,roads,1,False))
        full=dict(frontier(empty,roads,1,True))
        self.assertEqual(partial,dict.fromkeys(EDGES[0],0))
        expected=set(EDGES[0])
        for e in available_road_sites(empty,roads,1):
            expected.update(EDGES[e])
        self.assertEqual(set(full), expected)
        self.assertTrue(set(full)-set(partial))
        midpoint=EDGES[0][0]
        after=empty[:midpoint]+((0,1),)+empty[midpoint+1:]
        self.assertTrue(set(frontier(after,roads,1,True)).issubset(set(full.items())))
        self.assertTrue(all(settlement_site_open(after,i) for i,_ in frontier(after,roads,1,True)))
        self.assertTrue(set(NEIGHBORS[midpoint]).isdisjoint(dict(frontier(after,roads,1,True))))

    def test_settlement_supply_and_blocked_road_endpoint(self):
        roads=(1,)+(None,)*(len(EDGES)-1)
        b=[None]*len(POINTS)
        a,other=EDGES[0]
        b[a]=(0,1)
        self.assertNotIn(a,dict(frontier(tuple(b),roads,1,True)))
        self.assertNotIn(other,dict(frontier(tuple(b),roads,1,True)))
        b[-5:]=[(1,1)]*5
        self.assertEqual(frontier(tuple(b),roads,1,True),())

    def test_equivalent_fallback_makes_losing_a_redundant_site_less_costly(self):
        view=SimpleNamespace(board=Board((0,)*19,(6,)*19,()),roads=())
        with patch("planning_frontier_denial.quality",return_value=1.0), patch(
                "planning_frontier_denial.frontier",side_effect=lambda b,*_ : b):
            three=((0,0),(1,0),(2,0))
            two=three[:2]
            one=three[:1]
            self.assertAlmostEqual(capacity(view,three,1,"portfolio")-capacity(view,two,1,"portfolio"),.10)
            self.assertAlmostEqual(capacity(view,one,1,"portfolio")-capacity(view,(),1,"portfolio"),1.)
            self.assertEqual(capacity(view,three,1,"direct")-capacity(view,two,1,"direct"),1.)
            self.assertAlmostEqual(capacity(view,((0,1),),1,"portfolio"),.52)

    def test_winning_proofs_and_trade_are_never_reordered(self):
        a,b=Action("settlement",(0,)),Action("settlement",(1,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(6,8,5,4),turn=40,actions=(a,b))
        bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),score=lambda *a: 101)
        for new_v,action,queued in ((v,a,True),(v,Action("bank"),False),(v,a,False),
                (SimpleNamespace(**{**vars(v),"offer":object()}),a,False)):
            self.assertFalse(menu(bot,new_v,action,queued,"portfolio"))
        bot.last_certificate=(a,)
        bot.score=lambda *a: self.fail("must not evaluate a protected choice")
        self.assertFalse(menu(bot,v,a,False,"portfolio"))

    def test_checkpoint_validation(self):
        self.assertEqual(read({"mode":"portfolio","weight":5.5}),("portfolio",5.5))
        for value in (True, "3", 7, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                read({"mode":"portfolio","weight":value})

if __name__=="__main__":unittest.main()
