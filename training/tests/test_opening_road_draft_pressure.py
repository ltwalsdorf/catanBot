from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import train_opening_road_draft_pressure as job


class TestOpeningRoadDraftPressure(TestCase):
    def test_correct_draft_interval_for_each_seat(self):
        self.assertEqual(job.intermediate(0),(1,2,3,3,2,1))
        self.assertEqual(job.intermediate(1),(2,3,3,2))
        self.assertEqual(job.intermediate(2),(3,3))
        self.assertEqual(job.intermediate(3),())
        v=SimpleNamespace(seat=3,buildings=(None,))
        self.assertEqual(job.shadows(v),[v.buildings])

    def test_contested_port_count_and_short_site_drop(self):
        a=((0,1),None,None)
        b=((0,1),(1,1),None)
        v=SimpleNamespace(seat=0,buildings=a,roads=(),board=None)
        profiles=[((1,),(),()),((5,),(),(0,)),((4,),(),())]
        with patch.object(job,"board_features",return_value=profiles), patch.object(
            job,"road_expansion_sites",side_effect=lambda built,*_: ((1,1),(2,2)) if built==a else ((2,2),)):
            self.assertEqual(job.losses(v,0,[a,b]),[.5,1,.5,.5])
