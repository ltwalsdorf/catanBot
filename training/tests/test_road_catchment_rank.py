import unittest
from unittest.mock import patch

from train_road_catchment_rank import reach


class RoadCatchmentTests(unittest.TestCase):
    def test_already_reachable_sites_excluded_and_future_sites_deduplicated(self):
        with patch("train_road_catchment_rank.access",side_effect=[(1,),(1,2),(2,3)]), \
             patch("train_road_catchment_rank.available_road_sites",return_value=[0,1]):
            self.assertEqual(reach((),(None,None),0),({1},{2,3},2))

    def test_no_possible_second_road(self):
        with patch("train_road_catchment_rank.access",return_value=(1,)), \
             patch("train_road_catchment_rank.available_road_sites",return_value=[]):
            self.assertEqual(reach((),(),0),({1},set(),0))
