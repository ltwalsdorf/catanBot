from unittest import TestCase
from train_discard_bank_externality import gaps,payout


class DiscardBankExternalityTest(TestCase):
    def test_competitive_shortage_denies_both_until_all_can_be_paid(self):
        due=[[[0]*5 for _ in range(4)] for _ in range(13)]
        due[6][0][1]=1
        due[6][3][1]=2
        self.assertEqual(payout(due,[0,2,0,0,0]),[0,0,0,0])
        self.assertEqual(payout(due,[0,3,0,0,0]),[5,0,0,10])

    def test_single_claimant_gets_partial_payout(self):
        due=[[[0]*5 for _ in range(4)] for _ in range(13)]
        due[2][2][4]=3
        self.assertEqual(payout(due,[0,0,0,0,2]),[0,0,2,0])

    def test_matched_deficits_require_all_recipes_to_match(self):
        costs=((1,1,1,1,0),(0,0,0,2,3))
        self.assertEqual(gaps((2,1,0,1,2),costs),(1,2))
        self.assertEqual(gaps((1,1,0,1,2),costs),(1,2))
        self.assertNotEqual(gaps((1,1,0,2,2),costs),(1,2))
