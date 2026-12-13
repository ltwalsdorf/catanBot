import unittest
from board import TILES
from planning_purchase_window import BUY,discard_at_seven,loss_first_seven,funded_after,mass_income
from simulator import Game,Action


def scenario(tape):
    g=Game(61,dice=tape,deck=("knight",))
    t=g.board.numbers.index(6)
    other=next((i for i,n in enumerate(g.board.numbers) if n==6 and i!=t),None)
    site=next(x for x in TILES[t] if other is None or x not in TILES[other])
    g.buildings[site]=(0,1)
    g.players[0].cards[:]=[4,0,2,2,2]
    g.bank[:]=[19-n for n in g.players[0].cards]
    g.phase="main"
    return g

class PurchaseWindowTests(unittest.TestCase):
    def test_ordered_engine_rolls_reach_different_discard_boundary(self):
        for tape in ((7,6),(6,7)):
            with self.subTest(tape=tape):
                g=scenario(tape)
                g.step(BUY)
                self.assertEqual(sum(g.players[0].cards),7)
                g.step(Action("end"));g.step(Action("roll"))
                if tape[0]==6:
                    self.assertEqual(sum(g.players[0].cards),8)
                    g.step(Action("end"));g.step(Action("roll"))
                    self.assertIn(0,g.discards)
                    self.assertEqual(discard_at_seven(sum(g.players[0].cards)),4)
                else:
                    self.assertNotIn(0,g.discards)
                    self.assertEqual(discard_at_seven(sum(g.players[0].cards)),0)

    def test_four_to_one_comparison_identical_hand_size_effect(self):
        g=scenario((7,6))
        v=g.view()
        a=Action("bank",(0,1))
        # The lone building's port can discount wood; only use a 4:1 fixture.
        self.assertIn(a,v.actions)
        b,c=funded_after(v,a),funded_after(v,BUY)
        self.assertEqual(sum(b),sum(c))
        self.assertEqual(sum(b),7)
        mass=mass_income(v.board,v.buildings,v.robber,v.bank,v.seat)
        self.assertEqual(loss_first_seven(mass,sum(b)),loss_first_seven(mass,sum(c)))

    def test_zero_payout_matches_geometric_early_seven(self):
        for depth in (1,3,4):
            self.assertAlmostEqual(loss_first_seven(((0,5/6),),10,depth),5*(1-(5/6)**depth))
            self.assertEqual(loss_first_seven(((0,5/6),),7,depth),0.)
