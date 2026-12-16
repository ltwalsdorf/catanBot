from random import Random
from types import SimpleNamespace
import unittest

from board import Board,EDGES,POINTS
from planning_certified_finish import advance,initial
from planning_witness_turn import proposal,read,safe_follow,witnesses
from simulator import Action


class WitnessTurnTests(unittest.TestCase):
    def setUp(self):
        board=Board.generate(Random(187))
        self.bank=Action("bank",(0,2));self.end=Action("end")
        self.v=SimpleNamespace(seat=0,board=board,robber=board.numbers.index(0),development_remaining=20,
            hand=(5,1,0,1,0),bank=(14,18,19,18,19),buildings=(None,)*len(POINTS),
            roads=(0,)+(None,)*(len(EDGES)-1),road_award=None,scores=(4,3,5,6),
            phase="main",offer=None,turn=26,actions=(self.bank,self.end))

    def test_records_exact_bank_then_build_witness(self):
        found=proposal(self.v,((self.end,0.),(self.bank,-.1)),.08)
        self.assertIsNotNone(found)
        first,path,target,_=found
        self.assertEqual(first,self.bank)
        self.assertEqual([a.kind for _,a in path],["bank","settlement"])
        after=advance(initial(self.v),0,self.v.board,self.bank)
        state,build=path[1]
        self.assertEqual(after,state)
        self.assertEqual(target,advance(after,0,self.v.board,build))

    def test_only_follows_exact_public_state_and_never_suppresses_trade_or_proof(self):
        _,path,_,_=proposal(self.v,((self.end,0.),(self.bank,-.1)),.08)
        state,build=path[1]
        next_v=SimpleNamespace(**{**vars(self.v),"hand":state.hand,"bank":state.bank,"actions":(build,self.end)})
        self.assertEqual(safe_follow(next_v,self.end,path[1:],26,False),build)
        self.assertIsNone(safe_follow(next_v,self.end,path[1:],26,True))
        self.assertIsNone(safe_follow(next_v,Action("offer"),path[1:],26,False))
        self.assertIsNone(safe_follow(next_v,Action("buy"),path[1:],26,False))
        self.assertIsNone(safe_follow(next_v,self.end,path[1:],27,False))
        next_v.hand=self.v.hand
        self.assertIsNone(safe_follow(next_v,self.end,path[1:],26,False))

    def test_exact_endpoint_no_extra_actions_after_end(self):
        node=initial(self.v)
        _,path,out,*_=witnesses(self.v,node,((self.end,0.),))[self.end]
        self.assertEqual(path,((node,self.end),))
        self.assertEqual(out,node)
        self.assertEqual(read({"mode":"commit","floor":.08}),("commit",.08))
        with self.assertRaises(ValueError):
            read({"mode":"commit","floor":float("nan")})

if __name__=="__main__":unittest.main()
