import unittest

import training
import train_reject_only_premium_rank as t


class RejectOnlyPremiumRankTest(unittest.TestCase):
    def test_sampler_preserves_accept_and_counter(self):
        recs=[dict(job=[i,i%6,i%4,False],slots={k:dict(token=i,step=3,digest=str(i))})
              for i,k in enumerate(("reject","accept","reject","counter"))]
        rows=t.select_rows(recs,3)["false"]
        self.assertEqual([r["job"][0] for r in rows],[0,2])
        self.assertTrue(all(r["group"]=="reject" for r in rows))

    def test_neutral_control_cannot_charge_premium(self):
        features={"x":[0.]*len(t.core.BASE)}
        n=2+2*len(t.core.BASE)
        model=dict(scale=[1.]*n,coeff=[0.,.25]+[0.]*(n-2))
        result=t.choices(features,{"terminal":model,"card_value":model})
        self.assertEqual(result["neutral_rank"],0)
        self.assertEqual(result["card_value"],2)

    def test_whole_boards_disjoint(self):
        s=t.schedule(t.BAND)
        self.assertFalse({r[0] for r in s["fit"]}&{r[0] for r in s["hold"]})
        self.assertEqual(len(s["fit"]),432)
