import unittest
from random import Random

from board import Board,POINTS,TILES
from planning_bank_externality import expected,settings,trade,utility


class BankExternalityTests(unittest.TestCase):
    def test_exact_payment_and_stock(self):
        self.assertEqual(trade((3,1,0,0,0),(2,1,1,0,0),0,1,3),
                         ((0,2,0,0,0),(5,0,1,0,0)))
        with self.assertRaises(ValueError):
            trade((3,1,0,0,0),(2,1,1,0,0),0,3,3)

    def test_shortage_cancels_all_competing_claims(self):
        board=Board.generate(Random(2))
        tile=next(i for i,n in enumerate(board.numbers) if n)
        a,_,_,b,*_=TILES[tile]
        r=board.resources[tile]
        house=[None]*len(POINTS)
        house[a],house[b]=(0,1),(1,1)
        limited=tuple(int(i==r) for i in range(5))
        supplied=tuple(n*2 for n in limited)
        robber=board.resources.index(None)
        one=expected(board,tuple(house),limited,robber)
        two=expected(board,tuple(house),supplied,robber)
        self.assertGreater(two[0][r],one[0][r])
        self.assertGreater(two[1][r],one[1][r])

    def test_public_leader_transfer_not_own_value(self):
        zero=(0,)*5
        old=(zero,)*4
        new=(zero,(1,0,0,0,0),zero,zero)
        self.assertEqual(utility(new,old,0,zero,(4,8,4,4),False),0)
        self.assertLess(utility(new,old,0,zero,(4,8,4,4),True),0)
        self.assertGreater(utility(old,new,0,zero,(4,8,4,4),True),0)

    def test_settings(self):
        self.assertEqual(settings({"relative":True,"weight":10}),(True,10))
        with self.assertRaises(ValueError):
            settings({"relative":True,"weight":float("nan")})
