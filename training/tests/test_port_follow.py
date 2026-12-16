import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_port_follow import ARCH,FULL,policy,road_cost,settings
from simulator import Action

class PortFollowTests(TestCase):
    def test_shortest_route_uses_only_available_edges(self):
        b=((0,1),None,None,None)
        with (patch("planning_port_follow.EDGES",((0,1),(1,2),(2,3))),
              patch("planning_port_follow.INCIDENT",((0,),(0,1),(1,2),(2,))),
              patch("planning_port_follow.settlement_site_open",side_effect=lambda b,j:b[j] is None)):
            self.assertEqual(road_cost(3,b,(0,None,None),0),2)
            self.assertEqual(road_cost(3,b,(0,0,None),0),1)
            self.assertIsNone(road_cost(3,b,(0,1,None),0))
            self.assertIsNone(road_cost(3,((0,1),None,(1,1),None),(0,None,None),0))
    def test_narrow_end_override_preserves_points(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        b=policy(1,0,{**c,"architecture":ARCH,"port_follow":{"follow":True,"quality":False}})
        b.target=3;b.last_certificate=();b.last_winning_quote=()
        end=Action("end");road=Action("road",(0,))
        v=SimpleNamespace(seat=0,phase="main",offer=None,turn=12,scores=(3,2,3,2),actions=(road,end),
                          buildings=((0,1),None,None,None),roads=(None,),hand=FULL)
        with (patch("planning_port_follow.FirstPortRoadBot.choose",return_value=end),
              patch("planning_port_follow.road_cost",side_effect=lambda t,bb,r,s:0 if r[0]==0 else 1),
              patch("planning_port_follow.live_port",return_value=True),
              patch.object(b,"score",return_value=0)):
            self.assertEqual(b.choose(v),road)
            v.hand=(0,0,0,0,0)
            self.assertEqual(b.choose(v),end)
            v.hand=FULL;v.actions=(road,end,Action("city",(0,)))
            self.assertEqual(b.choose(v),end)
            v.actions=(road,end);b.cert_queue=(end,)
            self.assertEqual(b.choose(v),end)

    def test_configuration_does_not_allow_implicit_follow(self):
        self.assertEqual(settings({"follow":False,"quality":True}),(False,(True,1.5)))
        with self.assertRaises(ValueError):
            settings({"follow":1,"quality":True})
