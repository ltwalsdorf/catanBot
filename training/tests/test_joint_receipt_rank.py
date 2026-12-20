from types import SimpleNamespace
import unittest
from unittest.mock import patch

from board import Board,TILES
import train_joint_receipt_rank as job


class JointReceiptTest(unittest.TestCase):
    def test_shortage_only_pays_solo_claimant_up_to_stock(self):
        asks=((0,3,2,1,0),(0,0,2,0,0),(0,0,0,2,0),(0,0,0,0,0))
        own,left=job.receipt((1,2,3,3,2),asks,0)
        self.assertEqual(own,(0,2,0,1,0))
        self.assertEqual(left,(1,0,3,0,2))
        own2,_=job.receipt(left,asks,0)
        self.assertEqual(own2,(0,0,0,0,0))

    def test_same_roll_funds_two_resources_jointly(self):
        # Synthetic number layout isolates one tile for each city ingredient.
        a,b=0,18
        numbers=tuple(6 if i in (a,b) else 0 for i in range(19))
        resources=tuple(3 if i==a else 4 if i==b else None for i in range(19))
        setup=[None]*54
        setup[TILES[a][0]]=setup[TILES[b][0]]=(0,1)
        v=SimpleNamespace(board=Board(resources,numbers,()),seat=0,robber=1)
        node=SimpleNamespace(buildings=tuple(setup),roads=(None,)*72,
                             bank=(19,)*5,hand=(0,0,0,1,2))
        with patch.object(job.core,"access",return_value=()):
            self.assertEqual(job.distribution(v,node),(5,1296-31**2,1296-31**2,0))
            # If it needs two ore, it takes two sixes. Stock cannot pay the
            # second one if the bank only holds one ore initially.
            node.hand=(0,0,0,1,1)
            self.assertEqual(job.distribution(v,node),(0,25,25,0))
            node.bank=(19,19,19,19,1)
            self.assertEqual(job.distribution(v,node),(0,0,0,0))
