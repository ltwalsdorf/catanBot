import unittest
from unittest.mock import patch

import train_aligned_bank_wait_rank as job


class AlignedBankWaitTest(unittest.TestCase):
    def test_bank_natural_is_reversed_into_wait_then_bank(self):
        pair=[[1,10,0],[0,10,1]]
        row={"position":{"orientation":-1,"rollouts":[pair],"x":[0.]}}
        out=job.aligned(row)
        self.assertEqual(out["position"]["rollouts"],[pair[::-1]])
        self.assertEqual(row["position"]["rollouts"],[pair])

    def test_wait_natural_is_already_canonical(self):
        pair=[[0,10,0],[1,10,1]]
        row={"position":{"orientation":1,"rollouts":[pair],"x":[0.]}}
        self.assertEqual(job.aligned(row)["position"]["rollouts"],[pair])

    def test_same_canonical_gain_changes_wait_but_keeps_bank(self):
        rows=[dict(strict=s,bucket=k,position=dict(orientation=t,x=[0.],
               rollouts=[[[0,10,0],[1,10,0]]])) for s in (False,True)
              for k,t in (("bank",-1),("end",1))]
        with patch.object(job,"predict",return_value=.2):
            result=job.metrics(rows,dict(base={},aligned={}))
        for market in result.values():
            self.assertEqual(market["by_direction"]["bank"]["aligned_edits"],0)
            self.assertEqual(market["by_direction"]["end"]["aligned_edits"],1)
            self.assertEqual(market["by_direction"]["end"]["matched_edits"],1)
