import unittest
from unittest.mock import patch
import training
import train_prefix_transfer_rank as t


class PrefixTransferRankTest(unittest.TestCase):
    def test_duplicate_alternate_position_is_excluded(self):
        baseline=dict(band="3-4",state_key="same",token="a")
        novel=dict(band="3-4",state_key="different",token="b")
        rows=[dict(job=(1,0,0,False,"incumbent"),candidates=[baseline],edited=False),
              dict(job=(1,0,0,False,"previous"),candidates=[baseline,novel],edited=False)]
        a,b=t.deduplicate(rows)
        self.assertEqual(a["menus"]["3-4"],baseline)
        self.assertEqual(b["menus"]["3-4"],novel)
        self.assertEqual(b["duplicate_incumbent_states"],1)

    def test_matched_head_budget_and_source_mix(self):
        rows=[{"row":dict(job=(i,0,0,u,p),band=b,token=str(i))}
              for b in ("3-4","5-7") for u in (False,True)
              for p in ("incumbent","previous") for i in range(6)]
        def fake(menus,labels,context):
            self.assertEqual(menus,labels)
            self.assertTrue(context)
            return [m["row"]["job"][-1] for m in menus]
        with patch.object(t,"fit",side_effect=fake):
            result=t.build(rows)
        self.assertEqual(result["control"],["incumbent"]*24)
        self.assertEqual(result["mixed"].count("incumbent"),12)
        self.assertEqual(result["mixed"].count("previous"),12)
