from unittest import TestCase

from board import EDGES,INCIDENT,NEIGHBORS
from planning_settlement_road_guard import DIRECT,AFTER_ROAD,availability,exposed,removal,settings
from simulator import Game


class SettlementGuardTest(TestCase):
    def test_neighbor_protection_and_maximum_remaining(self):
        v=0;j=NEIGHBORS[v][0];remaining=next(x for x in range(len(INCIDENT)) if x not in (v,*NEIGHBORS[v]))
        self.assertEqual(removal([(v,3),(j,2),(remaining,1)],v),1)

    def test_exact_cut_at_a_rival_connected_junction(self):
        def walk(v,vs,es):
            if len(es)==4:
                center=vs[2]
                free=[e for e in INCIDENT[center] if e not in es]
                if free:return vs,es,free[0]
                return None
            for edge in INCIDENT[v]:
                q=next(i for i in EDGES[edge] if i!=v)
                if q in vs:continue
                a=walk(q,vs+[q],es+[edge])
                if a:return a
        vs,es,f=next(a for start in range(len(INCIDENT)) if (a:=walk(start,[start],[])))
        g=Game()
        for e in es:g.roads[e]=0
        g.roads[f]=1
        self.assertIn((1,vs[2],2,DIRECT),exposed(tuple(g.buildings),tuple(g.roads),0))
        n=NEIGHBORS[vs[2]][0]
        g.buildings[n]=(0,1)
        self.assertFalse(any(i==vs[2] for _,i,_,_ in exposed(tuple(g.buildings),tuple(g.roads),0)))

    def test_cost_and_config(self):
        self.assertLess(availability({DIRECT:1.},AFTER_ROAD),availability({DIRECT:1.},DIRECT))
        with self.assertRaises(ValueError):settings({"funded":True,"weight":9})
