import unittest
from dataclasses import asdict
from planning_v2 import PlanningParameters
from planning_snake import Snake
from train_draft_growth import KEYS,config,initial,resample,weights


class DraftGrowthTests(unittest.TestCase):
    def setUp(self):
        env=asdict(PlanningParameters())
        env["city_resources"]=.4
        self.base={"parameters":env,"snake":asdict(Snake(1.25,1.45,.05,1.6,.28,.08)),
                   "commit_finish":{"budget":670},"winning_offer":{"max_pay":3},
                   "trade_premium":{"minimum":1.2}}

    def test_only_touched_fields_may_change(self):
        new=config(self.base,{k:.5 for k in KEYS})
        self.assertGreater(new["snake"]["synergy"],self.base["snake"]["synergy"])
        for grp,v in self.base.items():
            for k,value in v.items():
                if grp+":"+k not in KEYS:
                    self.assertEqual(new[grp][k],value)

    def test_ablation_isolates_the_requested_block(self):
        pop1=initial(self.base)
        pop2,_=resample(1,self.base,pop1)
        pop3,_=resample(2,self.base,pop2)
        self.assertEqual([len(x) for x in (pop1,pop2,pop3)],[12,10,9])
        a=dict(pop3)
        self.assertEqual(a["g3-snake-only"]["parameters"],self.base["parameters"])
        self.assertEqual(a["g3-parameters-only"]["snake"],self.base["snake"])
        self.assertNotEqual(weights(a["g3-center"]),weights(self.base))
