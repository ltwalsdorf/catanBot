"""The proposer only scores public, payable project paths."""
import unittest
from types import SimpleNamespace
import training
from board import POINTS,TILES
from simulator import Action,COSTS
from train_project_menu_rank import DICE_WEIGHTS,buy,initial,merit,propose,rates


class ProjectMenuTests(unittest.TestCase):
    def test_payout_weights_and_shortage_match_simulator(self):
        building=[None]*len(POINTS)
        a,b=TILES[0][:2]
        building[a]=(0,2)
        building[b]=(1,1)
        board=SimpleNamespace(numbers=(6,)+(0,)*18,resources=(4,)+(None,)*18)
        v=SimpleNamespace(board=board,robber=1,seat=0)
        s=SimpleNamespace(buildings=tuple(building),bank=(19,19,19,19,1))
        self.assertEqual(sum(w for w,_,__ in rates(v,s)),36)
        w,p,left=list(rates(v,s))[4]
        self.assertEqual(w,DICE_WEIGHTS[6])
        self.assertEqual((p[4],left[4]),(0,1))
        building[b]=None
        s.buildings=tuple(building)
        self.assertEqual([(p[4],l[4]) for _,p,l in rates(v,s)][4],(1,0))

    def test_dev_purchase_does_not_assume_card_type(self):
        s=SimpleNamespace(buildings=(),roads=(),hand=COSTS["buy"],bank=(5,)*5,
                          scores=(3,2,2,2),seat=0,road_award=None)
        root=initial(s)
        end=buy(s,root)
        self.assertEqual(end.hand,(0,)*5)
        self.assertEqual(end.points,root.points)
        self.assertEqual(end.bank,tuple(5+c for c in COSTS["buy"]))

    def test_one_conversion_requires_payment_and_bank_card(self):
        from board import Board, EDGES
        tiles=Board((None,)*19,(0,)*19,())
        v=SimpleNamespace(board=tiles,robber=0,seat=0,development_remaining=10)
        s=SimpleNamespace(buildings=(None,)*len(POINTS),roads=(None,)*len(EDGES),
            hand=(4,0,0,1,1),bank=(19,)*5)
        trade=Action("bank",(0,2))
        enabled=merit(v,s,trade,"buy")
        self.assertAlmostEqual(enabled,.72*.72+.012*6)
        s.bank=(19,19,0,19,19)
        self.assertLess(merit(v,s,trade,"buy"),enabled)

    def test_proposal_protects_danger_and_trade_phases_without_scoring(self):
        move=Action("buy")
        self.assertIsNone(propose(None,SimpleNamespace(phase="main",offer=object()),move,"city"))
        self.assertIsNone(propose(None,SimpleNamespace(phase="main",offer=None,seat=0,scores=(5,9,2,2)),move,"city"))


if __name__=="__main__":
    unittest.main()
