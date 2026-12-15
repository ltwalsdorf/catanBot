from types import SimpleNamespace
import unittest
from board import EDGES,INCIDENT,POINTS
from planning_award_block import configure,menu,policy_metrics,reach
from simulator import Action,available_road_sites,longest_road


def chain(n):
    def walk(v,vs,es):
        if len(es)==n:return vs,es
        for e in INCIDENT[v]:
            x=next(s for s in EDGES[e] if s!=v)
            if x in vs:continue
            p=walk(x,(*vs,x),(*es,e))
            if p:return p
        return None
    for v in range(len(POINTS)):
        p=walk(v,(v,),())
        if p:return p
    raise AssertionError("No test chain")


class AwardBlockTests(unittest.TestCase):
    def test_consuming_shared_edge_closes_rival_road_award(self):
        vs,es=chain(5)
        b=[None]*len(POINTS);r=[None]*len(EDGES)
        for e in es[:4]:r[e]=1
        extension=es[4]
        for v in vs[:5]:
            for e in INCIDENT[v]:
                if r[e] is None and e!=extension:r[e]=2
        b[vs[5]]=(0,1)
        b=tuple(b);r=tuple(r)
        self.assertIn(extension,available_road_sites(b,r,0))
        self.assertEqual(reach(b,r,1),5)
        after=r[:extension]+(0,)+r[extension+1:]
        self.assertEqual(longest_road(b,after,1),4)
        self.assertEqual(reach(b,after,1),4)
        v=SimpleNamespace(seat=0,buildings=b,roads=r,road_award=None,scores=(5,7,4,5))
        self.assertGreater(policy_metrics(v,after,False)-policy_metrics(v,r,False),
                           policy_metrics(v,after,True)-policy_metrics(v,r,True))

    def test_rejects_negotiations_and_protected_moves(self):
        a=Action("end")
        for updates,l in (({"phase":"setup_road"},False),({"offer":object()},False),({},True)):
            v=SimpleNamespace(**{**dict(phase="main",turn=40,offer=None,scores=(4,6,7,8),seat=0),**updates})
            b=SimpleNamespace(last_certificate=(),last_winning_quote=())
            self.assertEqual(menu(b,v,a,l,"block"),())

    def test_bad_controls_and_weight(self):
        self.assertEqual(configure({"mode":"block","weight":4.}),("block",4.))
        for v in (False,-.1,6,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                configure({"mode":"growth","weight":v})

if __name__=="__main__":unittest.main()
