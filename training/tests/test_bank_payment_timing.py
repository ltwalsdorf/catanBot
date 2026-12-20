import unittest
from collections import Counter
import train_bank_payment_timing as job


class PaymentTimingTest(unittest.TestCase):
    def test_distinct_balanced_panels(self):
        a,b=job.keys("fit"),job.keys("hold")
        self.assertFalse({r[0] for r in a}&{r[0] for r in b})
        self.assertEqual(set(Counter(r[1:] for r in a).values()),{12})

    def test_board_coverage_floor(self):
        x=[dict(seed=i,strict=b,position={"turn":0}) for i in range(20)
           for b in (False,True) for _ in range(2)]
        self.assertEqual(len(job.choose(x)),24)
        self.assertEqual(job.choose([r for r in x if not r["strict"] or r["seed"]<7]),[])
