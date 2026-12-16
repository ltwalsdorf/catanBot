import json
from pathlib import Path
from unittest import TestCase
from planning_award_runway import ARCH, AwardRunwayBot, funded, policy, readiness, settings, target

class AwardRunwayTests(TestCase):
    def test_defending_ties(self):
        self.assertEqual(target((4,6,2,1),1,0,5),7)
        self.assertEqual(target((5,4,4,3),0,0,5),5)
        self.assertEqual(target((0,0,0,0),None,0,3),3)

    def test_capacity_and_recipe(self):
        self.assertEqual(readiness(3,.3,2,2),0)
        self.assertGreater(readiness(3,.3,2,3),readiness(3,.3,1,3))
        self.assertGreater(readiness(3,.8,1,3),readiness(3,.3,1,3))
        self.assertEqual(funded((0,0,99,1,6),(0,0,0,2,3)),.5)

    def test_valid_config_only(self):
        for cfg in (None,{"context":1,"weight":1},{"context":True,"weight":float("nan")},{"context":True,"weight":4}):
            with self.assertRaises(ValueError):
                settings(cfg)
        self.assertEqual(settings({"context":True,"weight":1.4}),(True,1.4))

    def test_keeps_existing_finish_and_trade_layers(self):
        b=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        exact=policy(3,1,b)
        run=policy(3,1,{**b,"architecture":ARCH,"award_runway":{"context":True,"weight":.65}})
        self.assertIsInstance(run,AwardRunwayBot)
        for attr in ("policy","weights","finish","max_pay","trade_defense","premium"):
            self.assertEqual(getattr(run,attr),getattr(exact,attr))
