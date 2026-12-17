import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from simulator import Action
from test_coverage_first_rank import synthetic
from train_road_maritime_rank import BASE,FEATURES,compact,gate,projected_port,realize,road_targets


class RoadMaritimeTest(unittest.TestCase):
    def test_rejects_non_target_and_second_capture(self):
        self.assertEqual(realize(object(),object(),Action("end"),{},0),{})
        self.assertEqual(realize(object(),object(),Action("road",(0,)),{"road>bank":{}},0),{})

    def test_needs_both_directions_before_labeling(self):
        a=synthetic("fit",{"road>bank":18})
        b=synthetic("hold",{"road>bank":18})
        self.assertFalse(gate({"fit":a,"hold":b})[1])

    def test_only_new_legal_sites_credited(self):
        old=SimpleNamespace(buildings=(),roads=(None,))
        new=SimpleNamespace(buildings=(),roads=(0,))
        with patch("train_road_maritime_rank.access",side_effect=([2,4],[1,2])):
            self.assertEqual(road_targets(SimpleNamespace(seat=0),old,new),{4})

    def test_unused_port_is_prospective_and_discount_is_resource_specific(self):
        v=SimpleNamespace(seat=0,board=SimpleNamespace(ports=()),robber=0)
        node=SimpleNamespace(buildings=(None,None))
        def rate(ports,b,p,i):
            return 2 if b[1]==(0,1) and i==0 else 4
        with patch("train_road_maritime_rank.bank_rate",side_effect=rate),patch(
             "train_road_maritime_rank.production",return_value=[(.2,0,0,0,0)]):
            self.assertEqual(projected_port(v,node,{0,1}),(1,.05))
            self.assertEqual(node.buildings,(None,None))

    def test_compact_control_excludes_network_fields(self):
        r=[{"position":{"x":[0]*len(FEATURES),"target_sites":[]}}]
        self.assertEqual(len(compact(r)[0]["position"]["x"]),len(BASE))
