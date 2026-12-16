from types import SimpleNamespace
import unittest
from unittest.mock import patch

from board import EDGES
from planning_road_frontier import RoadFrontierBot,RoadFrontier,reachable,append_edge,configure
from planning_winning_offer import WinningOfferBot
from simulator import Game,Action,available_road_sites,longest_road


class RoadFrontierTests(unittest.TestCase):
    def test_contested_edge_not_always_rival_delay(self):
        g=Game(61)
        for v,s in ((1,1),(7,1),(9,0)):g.buildings[v]=(s,1)
        for e,s in ((0,1),(4,1),(12,0),(5,0)):g.roads[e]=s
        b,r=tuple(g.buildings),tuple(g.roads)
        for routes, expected in ((r,1),(r[:4]+(None,)+r[5:],2)):
            with self.subTest(expected=expected):
                self.assertIn(1,available_road_sites(b,routes,0))
                self.assertIn(1,available_road_sites(b,routes,1))
                self.assertEqual(dict(reachable(b,routes,1,2))[3],1)
                updated=append_edge(routes,1,0)
                self.assertEqual(dict(reachable(b,updated,1,2))[3],expected)
                self.assertEqual(longest_road(b,routes,1),longest_road(b,updated,1))

    def test_occupied_rival_intersection_not_a_start(self):
        g=Game(61)
        g.roads[0]=1
        g.buildings[0]=(0,1)
        sites=dict(reachable(tuple(g.buildings),tuple(g.roads),1,1))
        self.assertNotIn(3,sites)  # 0–3 cannot start through the opponent's settlement.

    def test_protected_road_not_reranked(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None),patch.object(WinningOfferBot,"choose") as base,patch("planning_road_frontier.edge_options") as opts:
            a=Action("road",(1,))
            bot=RoadFrontierBot(offer=(3,.12),road_frontier=RoadFrontier(3,2,1,.5,2,.2))
            bot.cert_queue=(a,);bot.cert_turn=12
            base.return_value=a
            self.assertEqual(bot.choose(SimpleNamespace(phase="main",seat=0,turn=12,actions=(a,),offer=None)),a)
            opts.assert_not_called()
