from unittest import TestCase
from types import SimpleNamespace as N
from planning_midgame_route import WIDTH,SNAP,PublicPace,context,read,route
from simulator import Game

class MidgameRouteTest(TestCase):
    def test_recent_public_counts_only(self):
        p=PublicPace()
        p.observe([N(viewers=None,kind="buy",data=(0,)),N(viewers=(0,),kind="buy",data=(0,)),
                   N(viewers=None,kind="build",data=(1,"settlement"))])
        x=p.features(0,1)
        self.assertAlmostEqual(x[2],1/6)
        self.assertAlmostEqual(x[4],1/4)
        p.observe([N(viewers=None,kind="turn",data=(0,)) for _ in range(13)])
        self.assertEqual(p.features(0,1),(0.,)*12)
    def test_history_control_gets_no_history(self):
        w=[[0.]*WIDTH for _ in range(2)];w[0][SNAP]=1.
        x=(.25,)*WIDTH
        self.assertEqual(route(read(dict(mode="snapshot",weights=w,floor=.02)),x),0)
        self.assertEqual(route(read(dict(mode="history",weights=w,floor=.02)),x),1)
    def test_context_well_formed(self):
        g=Game(1)
        self.assertEqual(len(context(g.view(seat=0),PublicPace())),WIDTH)
