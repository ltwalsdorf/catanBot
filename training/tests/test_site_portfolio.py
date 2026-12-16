from random import Random
from types import SimpleNamespace
from unittest import TestCase
from board import Board,NEIGHBORS,EDGES,POINTS,TOUCHES
from planning_site_portfolio import portfolio,site_pips,configure,values
from simulator import Action

class SitePortfolioTests(TestCase):
    def test_incompatible_sites_are_not_counted_as_two_settlements(self):
        a=0
        b=NEIGHBORS[a][0]
        c=next(x for x in range(len(POINTS)) if x not in (a,b) and x not in NEIGHBORS[a])
        self.assertEqual(portfolio([(a,4),(b,3)]),(4,0))
        self.assertEqual(portfolio([(a,4),(b,3),(c,2)]),(4,2))
        self.assertEqual(portfolio([]),(0,0))

    def test_site_pips_exclude_desert_and_conserve_incidence(self):
        b=Board.generate(Random(31))
        pip=site_pips(b)
        for r in range(5):
            self.assertEqual(sum(x[r] for x in pip),
                             6*sum(6-abs(7-n) for k,n in zip(b.resources,b.numbers) if k==r))

    def test_hidden_hand_and_actual_bank_not_needed(self):
        b=Board.generate(Random(16))
        h=[None]*len(POINTS);h[0]=(0,1)
        r=[None]*len(EDGES)
        start=NEIGHBORS[0][0]
        r[EDGES.index(tuple(sorted((0,start))))]=0
        nextsite=[q for q in NEIGHBORS[start] if q!=0]
        q=nextsite[0]
        v=SimpleNamespace(board=b,buildings=tuple(h),roads=tuple(r),robber=b.resources.index(None),
                          seat=0,scores=(3,2,2,2))
        a=Action("road",(EDGES.index(tuple(sorted((start,q)))),))
        row=next(values(v,[a],.5))
        self.assertEqual(row[0],a)
        self.assertGreater(row[1],0)
        self.assertEqual(row[3],0)
        self.assertEqual(v.roads,tuple(r))

    def test_profile_validation(self):
        key=dict(quality=1,second=2,denial=3,scarcity=.5,scope="road",margin=.1)
        self.assertEqual(configure(key),(1,2,3,.5,"road",.1))
        for patch in ({"margin":-1},{"second":float("nan")},{"scope":"bothx"},{"quality":True},{"f":0}):
            with self.assertRaises(ValueError):
                configure({**key,**patch})
