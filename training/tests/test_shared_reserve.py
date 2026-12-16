from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from simulator import Action, Game, COSTS
from planning_shared_reserve import (funding_clock, options, select, SharedReserveBot, WinningOfferBot)
import train_shared_reserve as tr


class SharedReserveTests(TestCase):
    def test_double_recipe_cannot_reuse_inventory(self):
        hand=cost=COSTS["city"]
        rates=(.2,.2,.2,.3,.4)
        ports=(4,)*5
        self.assertEqual(funding_clock(hand,cost,rates,ports),0.)
        self.assertGreater(funding_clock(hand,tuple(2*x for x in cost),rates,ports),0.)

    def test_observed_bank_menu_runtime_pilot_and_turn_lock(self):
        g=Game(7102);g.turn=64;g.phase="main";g.active=0;g.robber=1;g.road_award=0
        for i,p,n in ((3,0,2),(5,0,1),(7,0,1),(9,0,2),(14,1,1),(16,2,1),(18,1,1),
                      (21,2,1),(25,3,2),(28,2,1),(33,2,1),(35,2,1),(37,3,1),(40,3,1),
                      (44,1,1),(50,1,1),(52,1,1)):
            g.buildings[i]=(p,n)
        for p,es in enumerate(((2,3,4,5,6,7,12),(19,20,21,26,27,55,62,64,70,71),
                               (22,23,39,40,41,42,49),(37,43,44,45,52,56))):
            for e in es:g.roads[e]=p
        g.players[0].cards[:]=(0,0,9,0,0)
        g.bank[:]=(18,13,7,17,18)
        a,b,c=[Action("bank",(2,z)) for z in (0,1,3)]
        for x in (a,b,c):g.validate(x)
        v=g.view()
        bot=SharedReserveBot.__new__(SharedReserveBot)
        bot.shared_reserve=("shared",7.)
        bot.last_certificate=bot.last_winning_quote=()
        bot.score=lambda _,x:3. if x in (a,b,c) else 0.
        for locked in (False,True):
            bot.cert_queue=(a,) if locked else ()
            bot.reserve_turn=-1
            with patch.object(WinningOfferBot,"choose",return_value=a):
                self.assertEqual(select(a,options(bot,v,a,locked=locked,mode="separate"),weight=7.)[0],a if locked else c)
                self.assertEqual(bot.choose(v),a if locked else b)
                self.assertEqual(bot.choose(v),a)
            finished=SimpleNamespace(winner=None)
            def advance(action):
                self.assertEqual(action,a)
                finished.winner=0
            sim=SimpleNamespace(game=finished,decision=lambda:(bot,v),advance=advance)
            with patch.object(bot,"choose",return_value=a),patch.object(tr,"Simulation",return_value=sim),                  patch.object(tr.core,"seats_for",return_value=()):
                row=tr.pilot({},(7102,0,0))
            self.assertEqual(row[3]["7.0"],{"untouched" if locked else "different_edits":1})
        with self.assertRaises(ValueError):
            options(bot,v,a,locked="shared",mode="separate")
