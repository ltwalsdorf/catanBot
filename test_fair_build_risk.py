from copy import deepcopy
from unittest import TestCase
from fit_fair_build_risk import LOW,FIT,summarize


class FairRiskProbeTest(TestCase):
    def test_complete_case_match_and_no_held_leakage(self):
        x=[1.,.4,.5,1,0,.2]
        rows=[[5,x,.1,0,"reject"],[9,x,.8,1,"accept"],[13,x,None,0,"accept"]]
        raw={"ordinary":[dict(seat=0,seed=LOW,census={},rows=rows),
                         dict(seat=0,seed=LOW+FIT,census={},rows=deepcopy(rows))],
             "conservative":[dict(seat=0,seed=LOW+FIT,census={},rows=deepcopy(rows))]}
        result=summarize(raw)
        self.assertEqual(result["training_offers"],2)
        for game in raw["ordinary"][1:]+raw["conservative"]:
            for r in game["rows"]:r[3]=1-r[3]
        new=summarize(raw)
        self.assertEqual(result["weights"],new["weights"])
        self.assertEqual(result["results"]["ordinary"]["covered"],2)
        self.assertEqual(result["results"]["ordinary"]["held_offers"],3)
