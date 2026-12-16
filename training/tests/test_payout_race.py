from types import SimpleNamespace
import unittest

from board import Board,TILES,POINTS
from planning_payout_race import WEIGHT,configure,menu,payouts,value
from simulator import Action


class PayoutRaceTests(unittest.TestCase):
    def test_rearranged_equal_pips_keep_marginal_but_not_joint(self):
        self.assertAlmostEqual(sum(WEIGHT),1.)
        ours=tuple(int(n==6) for n in range(2,13))
        same=tuple(2*int(n==6) for n in range(2,13))
        delayed=tuple(2*int(n==8) for n in range(2,13))
        self.assertAlmostEqual(value(ours,same,"independent"),value(ours,delayed,"independent"))
        self.assertLess(value(ours,same,"joint"),value(ours,delayed,"joint"))

    def test_finite_bank_partial_only_if_single_claimant(self):
        board=Board((0,)+(None,)*18,(6,)+(0,)*18,())
        a,b=TILES[0][:2]
        built=[None]*len(POINTS)
        built[a]=(0,2)
        alone=payouts(board,tuple(built),(1,0,0,0,0),-1)
        self.assertEqual(alone[4][0][0],1)
        built[b]=(1,1)
        for p in (0,1):
            self.assertEqual(payouts(board,tuple(built),(1,0,0,0,0),-1)[4][p][0],0)
            self.assertEqual(payouts(board,tuple(built),(3,0,0,0,0),0)[4][p][0],0)
        self.assertEqual(payouts(board,tuple(built),(3,0,0,0,0),-1)[4][0][0],2)

    def test_protected_and_wrong_phase(self):
        a=Action("city",(0,))
        b=SimpleNamespace(last_certificate=(),last_winning_quote=())
        for phase,queued,offer,points in (("main",True,None,4),("setup_settlement",False,None,4),
                 ("main",False,object(),4),("main",False,None,9)):
            v=SimpleNamespace(phase=phase,seat=0,offer=offer,scores=(points,4,5,6))
            self.assertFalse(menu(b,v,a,"joint",queued))

    def test_invalid_checkpoints(self):
        self.assertEqual(configure({"mode":"joint","weight":7}),("joint",7))
        for w in (True,float("inf"),float("nan"),17,-1):
            with self.assertRaises(ValueError):
                configure({"mode":"joint","weight":w})

if __name__=="__main__":unittest.main()
