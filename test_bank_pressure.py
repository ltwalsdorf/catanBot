import json
from pathlib import Path
import unittest
from planning_bank_pressure import ARCH,DICE,FEATURES,claims,configure,curve,payments,policy,stocks
from simulator import Action,Game
from board import TILES

class BankPressureTests(unittest.TestCase):
    def test_shared_claims_can_fail_where_one_player_gets_a_partial_payout(self):
        self.assertEqual(payments(1,(2,0,0,0)),(1,0,0,0))
        self.assertEqual(payments(1,(1,1,0,0)),(0,0,0,0))
        self.assertEqual(payments(2,(1,1,0,0)),(1,1,0,0))
        self.assertEqual(payments(0,(0,0,0,0)),(0,0,0,0))
    def test_fixed_board_two_roll_expectation_accounts_for_first_roll_spending(self):
        t=[(0,0,0,0)]*11;t[4]=(1,1,0,0)  # one of the two-number claims, on a 6
        one,two=curve(tuple(t),2)
        p=DICE[4]/36
        self.assertAlmostEqual(one[0],p)
        self.assertAlmostEqual(two[0],p*(1-p))
        self.assertEqual(one[0],one[1])
        self.assertEqual(two[2],0.)
        self.assertEqual(curve(tuple(t),1),((0.,)*4,(0.,)*4))
    def test_actual_production_matches_shared_stock_prediction(self):
        g=Game(424)
        tile=next(i for i,n in enumerate(g.board.numbers) if n==6 and i!=g.robber)
        i,j=TILES[tile][0],TILES[tile][2]
        g.buildings[i]=(0,1);g.buildings[j]=(1,1)
        r=g.board.resources[tile]
        take=tuple(18*(k==r) for k in range(5));g.transfer(None,3,take)
        predicted=payments(g.bank[r],claims(g.board,tuple(g.buildings),g.robber)[r][4])
        g.phase="roll";g.dice=iter([6]);g.step(Action("roll"));g.check_invariants()
        self.assertEqual(predicted,(0,0,0,0))
        self.assertEqual(g.bank[r],1)
    def test_stock_moves_match_real_maritime_exchange_and_plenty(self):
        g=Game(17);g.phase="main";g.turn=4
        g.transfer(None,0,(4,0,0,0))
        for a in (Action("bank",(0,2)),Action("plenty",(0,0,0,1,1))):
            g.players[0].development=[("plenty",0)]
            predicted=stocks(g.view(),a)
            g.step(a);g.check_invariants()
            self.assertEqual(predicted,(tuple(g.bank),tuple(g.players[0].cards)))
    def test_model_is_bounded_and_can_load_the_old_incumbent(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        d=dict(weights=[0.]*len(FEATURES),floor=.1)
        self.assertEqual(type(policy(4,0,c)).__name__,"WinningOfferBot")
        self.assertEqual(type(policy(4,0,{**c,"architecture":ARCH,"bank_pressure":d})).__name__,"BankPressureBot")
        d["floor"]=float("nan")
        with self.assertRaises(ValueError):configure(d)

if __name__=="__main__":unittest.main()
