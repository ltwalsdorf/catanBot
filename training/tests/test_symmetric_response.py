"""Unit checks for the frozen challenger-262 fitting rule."""
from copy import deepcopy
import json
from math import sqrt
from pathlib import Path
from unittest import TestCase
from train_symmetric_response import AXES, DIRECTIONS, SHRINK, candidates, consensus

class SymmetricResponseTests(TestCase):
    def setUp(self):
        self.base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.pop=candidates(self.base)
        self.evidence={k:{"halves":[0,0],"strict":{"gain":0},"unfinished":False} for k in self.pop}

    def test_orthogonal_and_balanced(self):
        for i,u in enumerate(DIRECTIONS):
            for j,v in enumerate(DIRECTIONS):
                self.assertEqual(sum(x*y for x,y in zip(u,v)),4 if i==j else 0)
        self.assertEqual(8,len(self.pop))
        for i in range(4):
            for axis in AXES:
                for key in axis:
                    g,k=key.split(".")
                    mid=sqrt(self.pop[f"{i}+"][g][k]*self.pop[f"{i}-"][g][k])
                    self.assertAlmostEqual(mid,self.base[g][k],places=6)

    def test_stable_ordinary_required(self):
        self.evidence["1+"]["halves"]=[.10,-.12]
        self.evidence["1+"]["strict"]["gain"]=.90
        self.assertIsNone(consensus(self.base,self.pop,self.evidence)[0])
        self.evidence["1+"]["halves"]=[.10,.10]
        self.evidence["1+"]["unfinished"]=True
        self.assertIsNone(consensus(self.base,self.pop,self.evidence)[0])

    def test_shrinkage_and_protected_settings(self):
        before=deepcopy(self.base)
        self.evidence["2+"]["halves"]=[.05,.04]
        cfg,n=consensus(self.base,self.pop,self.evidence)
        self.assertAlmostEqual(sqrt(sum(x*x for x in n["coordinates"])),SHRINK)
        self.assertTrue(all(u*x>0 for u,x in zip(DIRECTIONS[2],n["coordinates"])))
        self.assertEqual(self.base,before)
        self.assertNotEqual(cfg,self.base)
        for key in ("architecture","commit_finish","winning_offer","trade_defense"):
            self.assertEqual(cfg[key],self.base[key])
