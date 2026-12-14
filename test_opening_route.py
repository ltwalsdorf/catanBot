from unittest import TestCase
from planning_opening_route import WIDTH,context,route,configure,specialize
from planning_v2 import PlanningParameters
from simulator import Game

class OpeningRouteTest(TestCase):
    def test_context_width_seat_and_repeatability(self):
        g=Game(17)
        self.assertEqual(len(context(g.view(seat=1))),WIDTH)
        self.assertEqual(context(g.view(seat=1)),context(g.view(seat=1)))
        self.assertNotEqual(context(g.view(seat=1)),context(g.view(seat=2)))
    def test_context_vs_constant_and_abstain(self):
        w=[[0.]*WIDTH for _ in range(2)]
        w[0][1]=.2
        x=(1.,.5)+(0.,)*(WIDTH-2)
        self.assertEqual(route(configure(dict(mode="context",weights=w,floor=.04)),x),1)
        self.assertEqual(route(configure(dict(mode="static",weights=w,floor=.04)),x),0)
        self.assertEqual(route(configure(dict(mode="context",weights=w,floor=.11)),x),0)
    def test_specialization_only_selected_knobs(self):
        p=PlanningParameters()
        self.assertEqual(specialize(p,0),p)
        self.assertGreater(specialize(p,1).road_value,p.road_value)
        self.assertGreater(specialize(p,2).buy_value,p.buy_value)
        self.assertEqual(specialize(p,2).trade,p.trade)
