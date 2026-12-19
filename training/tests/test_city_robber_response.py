import unittest
from types import SimpleNamespace
from unittest.mock import patch

from simulator import Action
from train_city_robber_response import fit,capture,metrics


class CityRobberResponseTest(unittest.TestCase):
    def test_capture_filters_equal_exposure_and_locked_score(self):
        a,b = Action("city",(1,)),Action("city",(2,))
        v = SimpleNamespace(phase="main",scores=(5,6,5,7),seat=1,
                            actions=(a,b),turn=22)
        bot = SimpleNamespace(score=lambda _,m: 11-m.args[0])
        features = lambda _,m: [0]*9+[m.args[0]/5]
        with patch("train_city_robber_response.city_features",side_effect=features):
            p=capture(bot,v,a,15)
            self.assertEqual(p["sites"],[1,2])
            self.assertEqual(p["x"][:4],[1,1/7,.6,.7])
        with patch("train_city_robber_response.city_features",return_value=[0]*10):
            self.assertIsNone(capture(bot,v,a,15))
        v.scores=(5,6,5,9)
        self.assertIsNone(capture(bot,v,a,15))

    def test_auxiliary_uses_signed_exposure_but_scores_terminal_wins(self):
        rows=[dict(strict=False,position=dict(x=[1]+[0]*13),
                   outcomes=[[[0,4,8],[1,0,8]]]*5)]
        m=fit(rows)
        self.assertGreater(m["exposure"][0],0)
        m["terminal"][0]=.03
        m["exposure"][0]=.1
        result=metrics(rows,m)["0"]
        self.assertEqual((result["anchor"],result["terminal"],result["auxiliary"]),(0,0,5))
        self.assertEqual((result["anchor_hits"],result["auxiliary_hits"]),(20,0))
