import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_free_road_point_package import capture,install,fit,metrics


class FreeRoadPointPackageTest(unittest.TestCase):
    def test_only_new_site_can_justify_the_road_override(self):
        a,b=Action("road",(0,)),Action("road",(1,))
        v=SimpleNamespace(phase="free_road",seat=0,scores=(4,6,5,6),
                          roads=(None,None,None),hand=(1,1,1,1,0),
                          buildings=(None,)*4,actions=(a,b),turn=22)
        with patch("train_free_road_point_package.access",
                   side_effect=lambda _,r,j: [2,3] if r[2]==j else [2]), patch(
                   "train_free_road_point_package.available_road_sites",return_value=[2]),patch(
                   "train_free_road_point_package.site_info",return_value=(8,0,0,2)):
            result=capture(v,a,10,2)
            self.assertEqual(result["plans"][0],[["road",[1]],["road",[2]],["settlement",[3]]])
            self.assertIsNone(capture(v,a,10,1))
        self.assertEqual(install((None,None,None),1,0),(None,0,None))

    def test_built_is_not_terminal_win(self):
        r=dict(strict=False,position=dict(x=[1]+[0]*11,plans=[[],[]]),
               outcomes=[[[1,0,43],[0,1,45],[0,1,45]]]*5)
        got=metrics([r],fit([r]))["0"]
        self.assertEqual((got["rank"],got["nominal"],got["nominal_built"]),(5,0,5))

    def test_hypothetical_building_matrix_is_immutable_for_access_cache(self):
        from train_free_road_point_package import site_info
        v=SimpleNamespace(seat=0,board=SimpleNamespace(numbers=(6,),ports=()),
                          robber=-1,buildings=(None,None))
        def cached_access(buildings,roads,seat):
            hash(buildings)
            return ()
        with patch("train_free_road_point_package.TOUCHES",{0:(0,)}), patch(
                "train_free_road_point_package.accessible_rivals",return_value={}),patch(
                "train_free_road_point_package.access",side_effect=cached_access):
            self.assertEqual(site_info(v,(0,),0),(5,0,0,0))

    def test_second_stage_can_offer_one_road_then_town(self):
        from train_free_road_staged_package import capture as staged
        a,b=Action("road",(0,)),Action("road",(1,))
        v=SimpleNamespace(phase="free_road",seat=0,scores=(4,6,5,6),
                          roads=(None,None,None),hand=(1,1,1,1,0),
                          buildings=(None,)*4,actions=(a,b),turn=22)
        with patch("train_free_road_staged_package.access",
                   side_effect=lambda _,r,j: [2,3] if r[1]==j else [2]), patch(
                   "train_free_road_staged_package.site_info",return_value=(8,0,0,2)):
            result=staged(v,a,10,1)
            self.assertEqual(result["plans"][0],[["road",[1]],["settlement",[3]]])
