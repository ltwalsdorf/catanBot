import unittest
from types import SimpleNamespace

from board import TOUCHES
import train_snake_launch_portfolio as job


class LaunchPortfolioTest(unittest.TestCase):
    def test_road_and_settlement_are_not_double_counted(self):
        self.assertEqual(job.options({(0,)*5:36},(1,1,1,1,0)),(0,1,1,0,0))

    def test_buy_and_road_are_alternatives_not_joint_cost(self):
        self.assertEqual(job.options({(0,)*5:36},(1,1,1,1,1)),(1,1,1,1,0))

    def test_two_receipts_drawn_with_replacement(self):
        # One clay receipt buys access to road in addition to buy.
        f=job.options({(0,)*5:18,(0,1,0,0,0):18},(1,0,1,1,1))
        self.assertEqual(f,(.75,1,.75,1,0))

    def test_second_settlement_only_grants_starting_cards(self):
        q,z=0,len(TOUCHES)-1
        tile=TOUCHES[q][0]
        self.assertNotIn(tile,TOUCHES[z])
        class Board:
            numbers=tuple(6 if i==tile else 0 for i in range(19))
            resources=(1,)*19
        self.assertEqual(job.portfolio(Board(),q,z),(0,0,0,0,0))
