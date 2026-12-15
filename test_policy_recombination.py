import json
from pathlib import Path
import unittest

from train_policy_recombination import BLOCKS, CHAMP, PARENT, compare, configuration, effects, pop


class PolicyRecombinationTest(unittest.TestCase):
    def setUp(self):
        self.live, self.donor = [json.loads((Path("docs/models")/(k+".json")).read_bytes())
                                 for k in (CHAMP,PARENT)]

    def test_exact_endpoints_and_protected_heads(self):
        arms=pop(self.live,self.donor)
        self.assertEqual(len(arms),8)
        self.assertEqual(arms["000"],self.live)
        self.assertEqual(arms["111"]["parameters"],self.donor["parameters"])
        for bits,c in arms.items():
            for key,value in self.live.items():
                if key!="parameters": self.assertEqual(c[key],value)
            for i,(_,fields) in enumerate(BLOCKS):
                for field in fields:
                    endpoint = self.live if bits[i]=="0" else self.donor
                    self.assertEqual(c["parameters"][field],endpoint["parameters"][field])

    def test_invalid_block_code(self):
        for code in ("22x","10","1000"):
            with self.assertRaises(ValueError):
                configuration(self.live,self.donor,code)

    def test_orthogonal_contrast_orthogonality_and_incomplete_rows(self):
        rows={k:[[0,1+int(k[1]),4,0,26],[1,1+int(k[1]),4,0,26]] for k in pop(self.live,self.donor)}
        c=effects(rows)
        self.assertEqual(c["deck"],.25)
        self.assertEqual(sum(abs(v) for k,v in c.items() if k!="deck"),0)
        rows["001"][0][0]=7
        with self.assertRaises(ValueError):
            effects(rows)

    def test_unfinished_cannot_train_or_select(self):
        rows={k:[[0,1,4,0,26],[1,1,4,0,26]] for k in pop(self.live,self.donor)}
        rows["010"][0][1]=2
        self.assertTrue(compare(["010"],rows,rows)["010"]["eligible"])
        rows["010"][0][3]=1
        self.assertIsNone(effects(rows))
        self.assertFalse(compare(["010"],rows,rows)["010"]["eligible"])
