from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from simulator import Action, Game
from planning_robust_frontier import RobustFrontierBot, WinningOfferBot, options
import train_robust_frontier as tr


class RobustFrontierTests(unittest.TestCase):
    def test_real_road_menu_and_locked_twin(self):
        g=Game(7223);g.turn=55;g.active=3;g.phase="main"
        for site,p,n in ((10,3,2),(14,0,2),(15,0,2),(22,3,2),(26,0,2),(27,1,2),
                         (31,1,1),(34,2,2),(38,2,2),(43,1,1),(45,3,2),(49,1,2),(53,3,1)):
            g.buildings[site]=(p,n)
        for seat,edges in enumerate(((19,20,21,22,30),(37,40,43,44,45,46,54,61,67),
                                      (28,36,38,41,47,50,58,59,65),(16,24,62,64,70))):
            for e in edges:g.roads[e]=seat
        g.players[3].cards[:]=(1,2,1,1,0)
        v=replace(g.view(),hand_sizes=(14,7,8,5),scores=(6,8,4,8))
        a=Action("road",(69,))
        b=Action("road",(8,))
        g.validate(a);g.validate(b)
        bot=RobustFrontierBot.__new__(RobustFrontierBot)
        bot.robust_frontier=("worst",2.6)
        bot.last_certificate=bot.last_winning_quote=()
        bot.score=lambda _,x:3. if x==a else 2.85 if x==b else 0.
        for lock in (False,True):
            bot.cert_queue=(a,) if lock else ()
            with patch.object(WinningOfferBot,"choose",return_value=a):
                self.assertEqual(bot.choose(v),a if lock else b)
            finished=SimpleNamespace(winner=None)
            def advance(action):
                self.assertEqual(action,a)
                finished.winner=3
            sim=SimpleNamespace(game=finished,decision=lambda:(bot,v),advance=advance)
            with patch.object(bot,"choose",return_value=a),patch.object(tr,"Simulation",return_value=sim), \
                 patch.object(tr.core,"seats_for",return_value=()):
                row=tr.pilot({},(7223,0,3))
            self.assertEqual(row[3]["2.6"],{"untouched" if lock else "joint_only":1})
        with self.assertRaises(ValueError):
            options(bot,v,a,locked="worst",mode="mean")
