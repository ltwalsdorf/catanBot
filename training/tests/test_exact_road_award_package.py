from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from simulator import Action
import train_exact_road_award_package as lab


class PaidAwardTest(TestCase):
    def test_requires_real_award_gain_from_second_edge(self):
        a,b=Action("road",(1,)),Action("road",(2,))
        v=SimpleNamespace(seat=0,board=None,actions=(a,))
        root=SimpleNamespace(road_holder=1,hand=(2,2,0,0,0))
        first=SimpleNamespace(road_holder=1)
        second=SimpleNamespace(road_holder=0)
        with patch.object(lab,"initial",return_value=root),patch.object(lab,"advance",side_effect=[first,second]),patch.object(lab,"score",return_value=8),patch.object(lab,"steps",return_value=(b,)):
            self.assertEqual(list(lab.plans(v)),[(a,b,first,second,False)])
        first.road_holder=0
        with patch.object(lab,"initial",return_value=root),patch.object(lab,"advance",return_value=first),patch.object(lab,"score",return_value=8):
            self.assertEqual(list(lab.plans(v)),[])

    def test_requires_payment_for_both_roads(self):
        v=SimpleNamespace(seat=0,actions=(Action("road",(1,)),))
        root=SimpleNamespace(road_holder=1,hand=(2,1,0,0,0))
        with patch.object(lab,"initial",return_value=root):
            self.assertEqual(list(lab.plans(v)),[])
