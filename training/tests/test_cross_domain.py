"""Check deterministic sampling, legal parameter fields, and exact champion endgame policy."""
from pathlib import Path
from math import log,isclose
import json
import unittest

from planning_winning_offer import policy
from train_cross_domain import AXES, FIELDS, BOUNDS, config, delta, initial,resample

class CrossDomainTest(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())
    def test_initial_factors(self):
        pop=initial(self.c)
        self.assertEqual(len(pop),12)
        self.assertEqual(len({json.dumps(c,sort_keys=True) for _,c in pop}),12)
        for _,c in pop:
            self.assertEqual(c['winning_offer'],self.c['winning_offer'])
            self.assertEqual(c['commit_finish'],self.c['commit_finish'])
            self.assertEqual(c['trade_defense'],self.c['trade_defense'])
            policy(1,0,c)
        cp=config(self.c,[3.]*len(AXES))
        self.assertLessEqual(max(abs(d) for d in delta(cp,self.c).values()),BOUNDS+1e-6)
    def test_resample_repeatable(self):
        pop=initial(self.c);f={n:{"eligible":True} for n,_ in pop}
        a,d=resample(1,self.c,pop,f)
        b,e=resample(1,self.c,pop,f)
        self.assertEqual((a,d),(b,e))
        self.assertEqual(len(a),9)
        self.assertEqual(len(d["covariance"]),len(AXES))
        self.assertEqual(len({json.dumps(c,sort_keys=True) for _,c in a}),len(a))
