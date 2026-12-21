import unittest
from types import SimpleNamespace

from simulator import Action
from train_post_dev_receipt_rank import advance_receipt, fresh_units, vector


class PostDevelopmentReceiptTests(unittest.TestCase):
    def test_fresh_dependency_counts_only_shortfall_of_previous_hand(self):
        self.assertEqual(fresh_units((2,0,1,1,0),(1,0,1,1,0)),0)
        self.assertEqual(fresh_units((2,0,1,1,0),(1,1,1,1,2)),3)

    def test_postroll_knight_passes_through_one_robber_step(self):
        v=SimpleNamespace(seat=0,phase="main",turn=11,hand=(1,2,3,0,0))
        p=advance_receipt(None,v,Action("knight"),0)
        self.assertEqual(p,("knight",11,(1,2,3,0,0)))
        v.phase="robber"
        self.assertEqual(advance_receipt(p,v,Action("robber",(2,1)),0),p)
        self.assertIsNone(advance_receipt(None,v,Action("robber",(2,1)),0))
        v.turn=12
        self.assertIsNone(advance_receipt(p,v,Action("robber",(2,1)),0))

    def test_preroll_knight_and_rival_receipts_not_tracked(self):
        v=SimpleNamespace(seat=0,phase="roll",turn=11,hand=(1,2,3,0,0))
        self.assertIsNone(advance_receipt(None,v,Action("knight"),0))
        v.phase="main"
        self.assertIsNone(advance_receipt(None,v,Action("monopoly",(0,)),1))
        p=dict(x=[1],receipt=[2],project=[3])
        self.assertEqual(vector(p,"receipt"),[1,2])
        self.assertEqual(vector(p,"project"),[1,2,3])
