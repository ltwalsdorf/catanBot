from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from board import TILES,TOUCHES
from planning_build_horizon import BuildHorizonBot, WinningOfferBot, SHORT, features, menu, select
from simulator import Action,Game
from train_build_horizon import learn,metrics,next_build


class BuildHorizonTest(TestCase):
    def test_label_boundaries_and_fitter(self):
        self.assertEqual(next_build(22,[18,30]),0)
        self.assertEqual(next_build(22,[29]),1)
        rows=[((1.,x),int(x>0)) for x in (-3,-2,-1,-.5,.5,1,2,3)]*8
        fitted=learn(rows,2)
        self.assertGreater(fitted[1],0)
        self.assertLess(metrics(rows,fitted)["brier"],metrics(rows,[0.,0.])["brier"])

    def test_real_robber_target_uses_common_selector_and_lock(self):
        g=Game(665);g.phase="robber";g.turn=16
        first=next(t for t,n in enumerate(g.board.numbers) if n)
        corner=TILES[first][0];g.buildings[corner]=(1,1)
        second,site=next((t,v) for t,n in enumerate(g.board.numbers) if n and t not in TOUCHES[corner]
                         for v in TILES[t] if g.site_open(v) and first not in TOUCHES[v])
        g.buildings[site]=(2,1)
        a,b=Action("robber",(first,None)),Action("robber",(second,None))
        for q in (a,b):g.validate(q)
        view=g.view()
        bot=BuildHorizonBot.__new__(BuildHorizonBot)
        bot.last_winning_quote=bot.last_certificate=()
        bot.score=lambda _,q: 3 if q==a else 2.9 if q==b else -10
        bot.beliefs=lambda p:{(0,0,0,0,0):1.}
        self.assertEqual(features(bot,view,1)[:len(SHORT)],(1.,.1,0.,1/3,0.))
        w=(1.,0.,0.,0.,0.);bot.build_horizon=w,13.
        for locked in (False,True):
            bot.cert_queue=(a,) if locked else ()
            def x(_,v,rival):
                return (2. if rival==2 else -2.,0.,0.,0.,0.)
            with patch("planning_build_horizon.features",side_effect=x),patch.object(WinningOfferBot,"choose",return_value=a):
                self.assertEqual(select(a,menu(bot,view,a,locked=locked,w=w),weight=13.),a if locked else b)
                self.assertEqual(bot.choose(view),a if locked else b)
        with self.assertRaises(ValueError):
            menu(bot,view,a,locked="invalid",w=w)
