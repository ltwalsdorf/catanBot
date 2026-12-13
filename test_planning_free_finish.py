import unittest
from planning_free_finish import policy,route
from run import Simulation
from simulator import Action,Game,bundle
from test_planning_extended_finish import road_fixture,replay
from test_planning_trade_defense import RELEASE


def config():
    return RELEASE|{"architecture":"planning-free-finish-v1",
        "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
        "winning_offer":{"max_pay":3,"min_close":.12},"free_finish":{"extend":True,"budget":620,"focus":2}}


class FreeFinishTests(unittest.TestCase):
    def test_first_and_second_free_road(self):
        for n,count in ((4,1),(3,2)):
            g=road_fixture(n);g.step(Action("roads"));state=g.rng.getstate()
            line=route(g.view(),2,5,620,2)
            self.assertEqual([a.kind for a in line],["road"]*count)
            self.assertTrue(line[0] in g.legal_actions())
            replay(self,g,line);self.assertEqual(state,g.rng.getstate())

    def test_observer_tracks_remaining_free_road_and_queues_legal_line(self):
        b=policy(3,0,config());s=Simulation(1,[b,None,None,None],resource_observers=True)
        s.game=road_fixture(3);s.advance(Action("roads"))
        self.assertEqual(b.free_remaining,2)
        a=b.choose(s.game.view());self.assertEqual(a.kind,"road")
        s.advance(a);self.assertEqual(b.free_remaining,1)
        if s.game.phase=="free_road":
            a=b.choose(s.game.view());s.advance(a)
        self.assertEqual(s.game.winner,0);self.assertEqual(b.free_remaining,0)

    def test_only_legal_skip_then_city_when_roads_unavailable(self):
        from board import INCIDENT,NEIGHBORS
        g=Game(11);g.turn=4
        sites=[]
        for v,n in enumerate(NEIGHBORS):
            if not any(i in sites for i in n):sites.append(v)
            if len(sites)==6:break
        for i,v in enumerate(sites):g.buildings[v]=(0,2 if i<3 else 1)
        # Nine points and all connections from owned sites blocked.
        edges=set(e for v,b in enumerate(g.buildings) if b for e in INCIDENT[v])
        for i,e in enumerate(sorted(edges)):g.roads[e]=1+i%3
        g.phase="free_road";g.resume_phase="main";g.free_roads=1;g.played=True
        g.transfer(None,0,bundle([3,3,4,4,4]))
        self.assertEqual(g.legal_actions(),[Action("skip")])
        line=route(g.view(),1,5,620,2)
        self.assertEqual([a.kind for a in line],["skip","city"])
        replay(self,g,line)

    def test_same_cap_when_only_one_placement_allowed(self):
        g=road_fixture(3);g.step(Action("roads"))
        self.assertFalse(route(g.view(),1,5,620,2))
        self.assertFalse(route(g.view(),0,5,620,2))

if __name__=="__main__":unittest.main()
