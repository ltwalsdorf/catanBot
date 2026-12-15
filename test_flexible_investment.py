from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from simulator import Action,Game
from planning_flexible_investment import (
    FlexibleInvestmentBot,WinningOfferBot,opportunity,options,select)
import train_flexible_investment as tr


class FlexibleInvestmentTests(TestCase):
    def test_mutually_exclusive_draws_have_option_value(self):
        hand=(0,)*5
        goals=[((1,0,0,0,0),1.),((0,1,0,0,0),1.)]
        p=[((1,0,0,0,0),1),((0,1,0,0,0),1)]
        self.assertEqual(opportunity(hand,p,goals),(1.,.625))
        self.assertEqual(opportunity(hand,p,goals[:1]),(.625,.625))

    def test_positive_exact_bank_menu_and_runtime_lock(self):
        g=Game(22347005);g.turn=16;g.phase="main";g.active=0;g.robber=16
        g.bank[:]=(9,18,10,19,19);g.players[0].cards[:]=(5,0,2,0,0)
        for i,p in ((13,2),(15,2),(20,2),(25,3),(30,1),(32,0),(34,3),(37,1),(45,1),(46,0)):
            g.buildings[i]=(p,1)
        for p,es in enumerate(((47,55,59,65),(35,43,45,57),(19,21,22),(33,37,41))):
            for e in es:g.roads[e]=p
        a,b=Action("bank",(0,1)),Action("bank",(0,3))
        for x in (a,b):g.validate(x)
        v=replace(g.view(),development_remaining=20)
        bot=FlexibleInvestmentBot.__new__(FlexibleInvestmentBot)
        bot.flexible_investment=("flexible",7.)
        bot.last_certificate=bot.last_winning_quote=()
        bot.score=lambda _,x:3. if x in (a,b) else 0.
        for locked in (False,True):
            bot.cert_queue=(a,) if locked else ()
            bot.changed_turn=-1
            with patch.object(WinningOfferBot,"choose",return_value=a):
                self.assertEqual(select(a,options(bot,v,a,locked=locked,mode="committed"),weight=7.)[0],a)
                self.assertEqual(bot.choose(v),a if locked else b)
                self.assertEqual(bot.choose(v),a)
            finished=SimpleNamespace(winner=None)
            def advance(action):
                self.assertEqual(action,a)
                finished.winner=0
            sim=SimpleNamespace(game=finished,decision=lambda:(bot,v),advance=advance)
            with patch.object(bot,"choose",return_value=a),patch.object(tr,"Simulation",return_value=sim),                  patch.object(tr.core,"seats_for",return_value=()):
                row=tr.pilot({},(22347005,5,0))
            self.assertEqual(row[3]["7.0"],{"untouched" if locked else "joint_only":1})
        with self.assertRaises(ValueError):
            options(bot,v,a,locked="flexible",mode="committed")
