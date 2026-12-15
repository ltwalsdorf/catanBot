from unittest import TestCase
from unittest.mock import patch
from simulator import Action, Game
from board import TILES
from planning_recipe_denial import (debt,difference,menu,evaluate,RecipeDenialBot,WinningOfferBot)
from train_recipe_denial import arrays,learn,quality


class RecipeDenialTest(TestCase):
    def test_deficit_direction(self):
        self.assertGreater(debt(4,("city",),(0,0,0,2,0)),0.)
        self.assertEqual(debt(0,("city",),(0,0,0,2,0)),0.)
        self.assertEqual(debt(4,("city",),(0,0,0,2,3)),0.)
        self.assertEqual(difference((2,8),(3,4)),(-1,4))

    def test_paired_delta_sign_and_nested_null(self):
        pp=[[1,[[0]*4,0.,8],[[1,0,0,0],1.,8]],
            [2,[[0]*4,0.,8],[[1,0,0,0],1.,8]]]
        rows=[dict(x=[1.,0.],outcomes=pp),dict(x=[2.,0.],outcomes=pp)]
        self.assertEqual(arrays(rows,1)[1].tolist(),[1,1])
        m=quality(rows,learn(rows,2))
        self.assertLess(m["mse"],m["null_mse"])

    def test_exact_robber_menu_locked_and_unchanged_runtime(self):
        g=Game(63);g.phase="robber";g.turn=28
        t,z=[i for i,n in enumerate(g.board.numbers) if n][:2]
        a,b=Action("robber",(t,None)),Action("robber",(z,None))
        for x in (a,b):g.validate(x)
        v=g.view()
        c=RecipeDenialBot.__new__(RecipeDenialBot)
        c.last_certificate=c.last_winning_quote=()
        c.score=lambda _,x:3. if x==a else 2.9 if x==b else -10.
        c.recipe_denial=((),(1.,),4.)
        for lock in (False,True):
            c.cert_queue=(a,) if lock else ()
            with patch("planning_recipe_denial.context",return_value=()),                  patch("planning_recipe_denial.vector",side_effect=lambda v,x,s,c:(float(x==b),)),                  patch.object(WinningOfferBot,"choose",return_value=a):
                rows=menu(c,v,a,locked=lock)
                self.assertEqual(evaluate(c,v,rows,forecast=(),w=(1.,),gain=4.) or a,a if lock else b)
                self.assertEqual(c.choose(v),a if lock else b)
        with self.assertRaises(ValueError):
            menu(c,v,a,locked="invalid")
