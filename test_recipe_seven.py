import unittest
from itertools import product
from random import Random
from types import SimpleNamespace

from board import Board,TILES,TOUCHES
from planning_recipe_seven import configure,loss,payouts,options,select
from simulator import Action,COSTS


class RecipeSevenTests(unittest.TestCase):
    def test_best_discard_formula_matches_full_search(self):
        rng=Random(6711)
        goals=tuple((COSTS[k],w) for k,w in (("city",1.),("settlement",1.),("buy",.55),("road",.24)))
        def readiness(h):
            return max(w/(1+sum(max(0,c-n) for n,c in zip(h,cost)))**2 for cost,w in goals)
        for _ in range(45):
            h=tuple(rng.randrange(6) for _ in range(5))
            if sum(h)<=7:
                self.assertEqual(loss(h,goals,"recipe"),0.)
                continue
            discard=sum(h)//2
            best=max(readiness(s) for s in product(*(range(n+1) for n in h)) if sum(s)==sum(h)-discard)
            self.assertAlmostEqual(loss(h,goals,"recipe"),readiness(h)-best+.04*discard)
        self.assertEqual(loss((8,0,0,0,0),goals,"count"),loss((1,1,1,2,3),goals,"count"))
        self.assertNotEqual(loss((1,1,1,2,3),goals,"recipe"),loss((0,0,0,3,5),goals,"recipe"))

    def test_stock_and_robber_remove_payout(self):
        board=Board.generate(Random(83019))
        v=next(j for j,tiles in enumerate(TOUCHES) if sum(bool(board.numbers[t]) for t in tiles)==1)
        t=next(t for t in TOUCHES[v] if board.numbers[t])
        h=tuple((0,2) if j==v else None for j in range(len(TOUCHES)))
        r=board.resources[t]
        zero=(0,)*5
        large=(19,)*5
        limited=tuple(1 if i==r else 19 for i in range(5))
        self.assertEqual(payouts(board,h,t,large,0),((zero,30),))
        self.assertEqual(sum(w for d,w in payouts(board,h,-1,limited,0) if d[r]==1),6-abs(7-board.numbers[t]))
        h2=tuple((1,1) if j!=v and j in TILES[t] else x for j,x in enumerate(h))
        self.assertEqual(payouts(board,h2,-1,limited,0),((zero,30),))
        self.assertEqual(sum(w for d,w in payouts(board,h,-1,large,0) if d[r]==2),6-abs(7-board.numbers[t]))

    def test_proof_and_scoring_guard(self):
        end=Action("end")
        city=Action("city",(0,))
        bot=SimpleNamespace(last_certificate=(city,),last_winning_quote=None)
        self.assertEqual(options(bot,None,end,locked=False,mode="recipe"),())
        self.assertEqual(options(bot,None,end,locked=True,mode="recipe"),())
        self.assertEqual(select(end,[(city,-.10,.08)],weight=4.)[0],city)
        self.assertEqual(select(end,[(city,.10,-.08)],weight=4.)[0],end)
        with self.assertRaises(ValueError):configure({"mode":"missing","weight":4.})
