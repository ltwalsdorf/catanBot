import unittest

from train_robber_bank_ration_rank import pay_claims


class RobberBankRationTest(unittest.TestCase):
    def test_shortage_with_multiple_players_cancels_every_claim(self):
        self.assertEqual(pay_claims([0,3,0,1],3),[0,0,0,0])

    def test_shortage_with_one_player_pays_up_to_stock(self):
        self.assertEqual(pay_claims([0,3,0,0],2),[0,2,0,0])

    def test_just_enough_stock_pays_all_players(self):
        self.assertEqual(pay_claims([0,3,0,1],4),[0,3,0,1])
