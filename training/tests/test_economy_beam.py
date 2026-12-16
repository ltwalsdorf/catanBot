from types import SimpleNamespace
import unittest
from random import Random
from board import Board,EDGES,POINTS
from planning_certified_finish import State,steps
from planning_economy_beam import alternatives,configure,decide,merits
from simulator import Action


class EconomyBeamTests(unittest.TestCase):
    def test_two_step_bank_then_settlement_is_visible_only_to_lookahead(self):
        board=Board.generate(Random(187))
        b=(None,)*len(POINTS)
        r=(0,)+(None,)*(len(EDGES)-1)
        # After 4:1 wood for wool, one of each settlement resource remains.
        h=(5,1,0,1,0)
        state=State(b,r,h,(14,18,19,18,19),4,None)
        v=SimpleNamespace(seat=0,board=board,robber=board.numbers.index(0),development_remaining=20)
        bank,end=Action("bank",(0,2)),Action("end")
        self.assertIn(bank,tuple(steps(state,0,board)))
        shallow=merits(v,state,[bank,end],1)
        deep=merits(v,state,[bank,end],3)
        self.assertGreater(deep[bank],shallow[bank]+.7)
        self.assertEqual(deep[end],shallow[end])
        self.assertEqual(decide(v,state,((end,0.),(bank,-.10)),3,1.15)[0],bank)
        self.assertEqual(decide(v,state,((end,0.),(bank,-.10)),1,1.15)[0],end)
        self.assertEqual(state.hand,h)

    def test_no_changes_to_wins_and_trade_branches(self):
        a=Action("road",(0,))
        b=SimpleNamespace(last_certificate=(),last_winning_quote=(),score=lambda *a:1000)
        good=dict(seat=0,turn=40,scores=(6,5,7,7),phase="main",offer=None)
        for kwargs,action,q in (({},a,True),({},a,False),({},Action("confirm"),False),
                       ({"offer":object()},a,False),({"phase":"free_road"},a,False)):
            self.assertFalse(alternatives(b,SimpleNamespace(**{**good,**kwargs}),action,q))

    def test_reject_invalid_depth(self):
        self.assertEqual(configure({"depth":3,"weight":2.1}),(3,2.1))
        for d in (0,2,True,1.,10):
            with self.assertRaises(ValueError):
                configure({"depth":d,"weight":1.})
        with self.assertRaises(ValueError):
            configure({"depth":1,"weight":float("nan")})

if __name__=="__main__":unittest.main()
