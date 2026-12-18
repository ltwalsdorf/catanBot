import unittest

import training
import train_prior_spend_transfer as t


class PriorSpendTransferTest(unittest.TestCase):
    def test_census_prefixes_paired_and_disjoint(self):
        d=t.schedule(t.BAND)
        for part in d.values():
            self.assertEqual(len(part),1152)
            self.assertTrue(all(x[:4]==y[:4] and x[4]!=y[4] for x,y in zip(part[::2],part[1::2])))
        self.assertFalse({x[0] for x in d["fit"]}&{x[0] for x in d["hold"]})

    def test_no_rollouts_for_insufficient_direction_support(self):
        self.assertEqual(t.select({"fit":[],"hold":[]}),({"fit":[],"hold":[]},[],False))

    def test_agreement_uses_both_prefix_models(self):
        n=len(t.core.FEATURES)
        def m(v):
            return dict(center=[0.]*n,scale=[1.]*n,weights=[v]+[0.]*n)
        models=dict(pooled=m(.1),control=m(.09),exploratory=m(-.04))
        result=t.choose([0.]*n,models)
        self.assertEqual(result["pooled"],1)
        self.assertEqual(result["agreement"],0)
        models["exploratory"]=m(.05)
        self.assertEqual(t.choose([0.]*n,models)["agreement"],1)
