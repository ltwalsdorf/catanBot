from unittest import TestCase
from board import TOUCHES
from simulator import Game
from planning_joint_trade import configure,gains,race

class JointTradeTests(TestCase):
    def test_joint_one_roll_not_product_of_marginals(self):
        p=(.5,.5)
        self.assertLess(race((1,0),(1,0),p,True),race((1,0),(1,0),p,False))
        self.assertGreater(race((1,0),(0,1),p,True),race((1,0),(0,1),p,False))

    def test_exact_roll_forecast_matches_engine_in_place(self):
        for n in range(2,13):
            if n==7:continue
            g=Game(157,dice=iter([n]))
            t=next(t for t,num in enumerate(g.board.numbers) if num==n)
            vertices=[i for i,x in enumerate(TOUCHES) if t in x]
            g.buildings[vertices[0]]=(0,2)
            g.buildings[vertices[1]]=(1,1)
            expected=gains(g.board,tuple(g.buildings),g.robber,tuple(g.bank))[n-2][1]
            pre=[tuple(q.cards) for q in g.players]
            g.roll()
            actual=tuple(tuple(a-b for a,b in zip(q.cards,old)) for q,old in zip(g.players,pre))
            self.assertEqual(expected,actual)

    def test_single_claim_shortage_is_partial(self):
        g=Game(157)
        t=next(t for t,n in enumerate(g.board.numbers) if n==6)
        i=next(i for i,x in enumerate(TOUCHES) if t in x)
        g.buildings[i]=(0,2)
        bank=[0]*5; k=g.board.resources[t];bank[k]=1
        r=gains(g.board,tuple(g.buildings),g.robber,tuple(bank))[4][1]
        self.assertEqual(r[0][k],1)

    def test_bad_config(self):
        with self.assertRaises(ValueError):configure(dict(joint=True,mix=float("inf"),floor=.1))
