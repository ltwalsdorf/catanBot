import unittest

from board import EDGES,POINTS,INCIDENT,settlement_site_open
from planning_setup_chokepoint import score_routes,routes_after,settings


class SetupChokepointTests(unittest.TestCase):
    def test_single_claim_can_remove_multiple_sites(self):
        routes={4:{2},5:{2},8:{3}}
        vals={4:4.,5:3.,8:2.}
        self.assertAlmostEqual(score_routes(routes,vals,{2,3},False),4.9)
        self.assertAlmostEqual(score_routes(routes,vals,{2,3},True),.35*4.9+.65*2)

    def test_alternate_paths_and_direct_reach_survive_one_claim(self):
        routes={4:{2,3},5:{None}}
        vals={4:4.,5:3.}
        self.assertAlmostEqual(score_routes(routes,vals,{2,3},True),4.9)
        self.assertEqual(score_routes({}, {}, {2}, True),0.)

    def test_projected_legal_edge_unlocks_one_more_road(self):
        b=[None]*len(POINTS);b[7]=(0,1);b=tuple(b)
        r=(None,)*len(EDGES)
        opened={s for s in range(len(b)) if settlement_site_open(b,s)}
        for e in INCIDENT[7]:
            new,paths=routes_after(b,r,0,e,opened)
            self.assertEqual(new.count(0),1)
            self.assertEqual(new[e],0)
            self.assertTrue(set(paths)<=opened)
            self.assertTrue(all(None in edges or all(s in EDGES[k] for k in edges)
                                for s,edges in paths.items()))

    def test_valid_controller(self):
        self.assertEqual(settings({"robust":True,"weight":5}),(True,5))
        for cfg in ({"robust":"on","weight":5},{"robust":False,"weight":float("inf")}):
            with self.assertRaises(ValueError):settings(cfg)
