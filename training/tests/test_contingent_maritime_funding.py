import unittest
from types import SimpleNamespace
from unittest.mock import patch

import train_contingent_maritime_funding as job


class ContingentFundingTest(unittest.TestCase):
    def test_can_choose_different_give_resource_after_receipt(self):
        costs=[(1,0,0,0,0)]
        rolls=[(3,(0,4,0,0,0),(1,1,1,1,1)),
               (2,(0,0,4,0,0),(1,1,1,1,1)),
               (4,(1,0,0,0,0),(0,0,0,0,0))]
        self.assertEqual(job.option_counts(rolls,(4,)*5,costs),(4,7,9))

    def test_no_draw_from_empty_bank_and_uses_port_rate(self):
        costs=[(1,0,0,0,0)]
        rolls=[(2,(0,2,0,0,0),(0,1,1,1,1)),
               (3,(0,2,0,0,0),(1,1,1,1,1))]
        self.assertEqual(job.option_counts(rolls,(4,2,4,4,4),costs),(0,3,3))

    def test_multi_claim_shortage_and_sole_claim_partial_payout(self):
        board=SimpleNamespace(numbers=(6,),resources=(0,))
        state=SimpleNamespace(buildings=((0,2),(1,1)),hand=(0,)*5,bank=(1,)*5)
        with patch.object(job,"TILES",((0,1),)):
            self.assertEqual(job.payout(board,state,None,6,0),((0,)*5,(1,)*5))
            state.buildings=((0,2),None)
            self.assertEqual(job.payout(board,state,None,6,0),((1,0,0,0,0),(0,1,1,1,1)))
            self.assertEqual(job.payout(board,state,0,6,0),((0,)*5,(1,)*5))
