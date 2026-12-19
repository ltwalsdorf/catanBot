from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from simulator import Action
import train_road_response_survival as lab


class RoadResponseSurvivalTest(TestCase):
    def test_claim_preserves_roads_and_cannot_replace_an_existing_piece(self):
        v=SimpleNamespace(seat=0,buildings=(None,)*54,roads=(None,0))
        w=lab.response_board(v,0,2)
        self.assertEqual(w.buildings[0],(2,1))
        self.assertIs(w.roads,v.roads)
        with self.assertRaises(ValueError):
            lab.response_board(w,lab.NEIGHBORS[0][0],1)

    def test_robust_proxy_recomputes_lost_options_after_one_claim(self):
        v=SimpleNamespace(seat=0,buildings=(None,)*54,roads=(None,0))
        a=Action("road",(0,))
        with patch.object(lab,"rates",side_effect=lambda v,q:{8:10,9:8}[q]), patch.object(lab,"access",return_value=()), patch.object(lab,"expansions",side_effect=[({9:0},()),({},())]):
            worst,mean,hits=lab.survive(v,a,{8:0,9:0},[(0,1),(1,2)])
        self.assertEqual((worst,mean,hits),(0,6,2))
