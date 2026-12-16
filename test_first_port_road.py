import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from board import EDGES, POINTS
from planning_first_port_road import ARCH,first_road,options,policy,settings
from simulator import Action

class FirstPortRoadTests(TestCase):
    def make_bot(self):
        base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        return policy(12,0,{**base,"architecture":ARCH,"first_port_road":{"quality":True,"weight":5}})

    def test_preserves_inland_choice_without_material_port_gain(self):
        b=self.make_bot()
        a,x=Action("road",(0,)),Action("road",(1,))
        v=SimpleNamespace(seat=0,phase="setup_road",buildings=((0,1),),roads=(None,None),actions=(a,x))
        with (patch("planning_first_port_road.WinningOfferBot.choose",return_value=a),
              patch.object(b,"score",side_effect=lambda v,m:4. if m==a else 2.),
              patch("planning_first_port_road.options",side_effect=lambda v,e,q:(0.,None,None) if e==0 else (.3,1,1))):
            self.assertEqual(b.choose(v),a)
        with (patch("planning_first_port_road.WinningOfferBot.choose",return_value=a),
              patch.object(b,"score",side_effect=lambda v,m:4. if m==a else 2.),
              patch("planning_first_port_road.options",side_effect=lambda v,e,q:(0.,None,None) if e==0 else (.9,1,1))):
            self.assertEqual(b.choose(v),x)
            v.roads=(0,None);v.buildings=((0,1),(0,1))
            self.assertEqual(b.choose(v),a)
            self.assertFalse(first_road(v))

    def test_starts_with_real_port_not_any_coast(self):
        n=len(POINTS); b=((0,1),)+(None,)*(n-1)
        v=SimpleNamespace(seat=0,buildings=b,roads=(None,)*len(EDGES),board=object())
        features=[((0,0,0,0,0),(),()) for _ in range(n)]
        features[3]=((5,0,0,0,0),(),(0,))
        features[4]=((0,0,0,0,0),(),(1,))
        with (patch("planning_first_port_road.board_features",return_value=features),
              patch("planning_first_port_road.road_expansion_sites",return_value=((2,1),(3,2),(4,1)))):
            self.assertEqual(options(v,0,False),(1.,4,1))
            self.assertEqual(options(v,0,True)[1:],(3,2))
        with self.assertRaises(ValueError):
            settings({"quality":0,"weight":1.5})
