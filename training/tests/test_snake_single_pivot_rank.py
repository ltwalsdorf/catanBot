import unittest

from board import Board
from random import Random
from planning_snake import BLOCK,board_features,legal_mask,project,proxy_order
from train_snake_single_pivot_rank import forecast


class DraftPivotTest(unittest.TestCase):
    def test_zero_pivot_matches_nominal_and_one_pivot_is_legal(self):
        profiles=board_features(Board.generate(Random(101)))
        seq=(1,2,3,3,2,1)
        owners=[0,None,None,None]
        mask=legal_mask([None]*len(profiles))&~BLOCK[0]
        raw,by=project(profiles,mask,owners,seq,2)
        nominal,steps=forecast(profiles,mask,owners,seq,2,-1)
        self.assertEqual(nominal,raw)
        self.assertEqual(steps,[q for _,q in by])
        r,moves=forecast(profiles,mask,owners,seq,2,0)
        self.assertIsNotNone(r)
        self.assertNotEqual(moves[0],steps[0])
        order=[z for z in proxy_order(profiles,None,2) if mask&(1<<z)]
        self.assertEqual(moves[0],order[1])
        for q in moves:
            self.assertTrue(mask&(1<<q))
            mask&=~BLOCK[q]
        self.assertEqual(r,mask)
