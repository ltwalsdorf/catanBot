import unittest
from board import EDGES,POINTS
from planning_pass_belief import PassTracker,adjusted,build_opportunities,configure
from simulator import Event,Game,ResourceObservation,ZERO


class PassBeliefTests(unittest.TestCase):
    def setUp(self):
        city=(0,0,0,2,3)
        other=(0,0,1,1,3)
        self.a=(ZERO,city,other,ZERO)
        self.b=(ZERO,other,city,ZERO)
        self.weights={self.a:.5,self.b:.5}

    def test_discount_keeps_support_and_normalizes(self):
        x,changed=adjusted(self.weights,1,("city",),.55)
        self.assertTrue(changed)
        self.assertEqual(set(x),set(self.weights))
        self.assertAlmostEqual(sum(x.values()),1.)
        self.assertAlmostEqual(x[self.a],.55/1.55)
        x,changed=adjusted(self.weights,1,(),.55)
        self.assertIs(x,self.weights)
        self.assertFalse(changed)

    def test_resource_only_turnover_is_distinct_from_geometry_mode(self):
        def apply(mode,sites):
            tr=PassTracker(0,mode,.55)
            tr._weights=dict(self.weights)
            for v in sites:tr.buildings[v]=(1,1)
            bank=tuple(19-sum(h[i] for h in self.a) for i in range(5))
            o=ResourceObservation(0,ZERO,(0,5,5,0),bank,(Event("roll",(1,8)),Event("turn",(2,))))
            tr.update(o)
            return tr
        self.assertEqual(apply("legal",[]).updated,0)
        self.assertEqual(apply("cost",[]).updated,1)
        self.assertEqual(apply("legal",[0]).updated,1)

    def test_distinguishes_connected_settlement_and_city_supply(self):
        b=[None]*len(POINTS);r=[None]*len(EDGES)
        self.assertEqual(build_opportunities(b,r,1),())
        r[0]=1
        self.assertEqual(build_opportunities(b,r,1),("settlement",))
        b[-1]=(1,1)
        b[-5:-1]=[(1,2)]*4
        self.assertNotIn("city",build_opportunities(b,r,1))

    def test_tracker_replays_public_setup_geometry(self):
        g=Game(119)
        tr=PassTracker(0,"legal",.82)
        while g.phase.startswith("setup"):
            i=len(g.events)
            g.step(g.legal_actions()[0])
            o,=g.resource_views(i,(0,))
            tr.update(o)
            self.assertEqual(tuple(tr.buildings),tuple(g.buildings))
            self.assertEqual(tuple(tr.roads),tuple(g.roads))
            self.assertEqual(tr.ends,0)

    def test_rejects_invalid_discount(self):
        for w in (0,True,float("nan"),float("inf"),1.2):
            with self.assertRaises(ValueError):
                configure({"mode":"legal","discount":w})

if __name__=="__main__":unittest.main()
