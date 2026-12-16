from dataclasses import replace
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from planning_spend_frontier import (SpendFrontierBot,Frontier,apply,draws,horizon,
                                    initial,select,configure)
from planning_winning_offer import WinningOfferBot
from simulator import Action,COSTS,Game,bundle


class SpendFrontierTests(unittest.TestCase):
    def test_four_roll_pmf_preserves_probability(self):
        g=Game(23)
        g.buildings[0]=(0,1)
        v=g.view()
        self.assertAlmostEqual(sum(w for _,w in horizon(draws(v.board,v.buildings,v.bank,0,v.robber),4)),1)
        self.assertEqual(sum(w for _,w in draws(v.board,v.buildings,v.bank,0,v.robber)),36)

    def test_buy_only_charges_inventory_and_bank(self):
        g=Game(23)
        v=replace(g.view(),phase="main",hand=COSTS["buy"])
        before=initial(v)
        after,n=apply((before,0),v,Action("buy"))
        self.assertEqual(n,1)
        self.assertEqual(sum(after.hand),0)
        self.assertEqual(sum(after.bank)-sum(before.bank),3)
        self.assertEqual(after.points,before.points)

    def test_keeps_a_certified_move_even_if_other_plan_is_queued(self):
        with patch.object(WinningOfferBot,"__init__",return_value=None), patch.object(WinningOfferBot,"choose") as parent:
            bot=SpendFrontierBot(offer=(3,.12),frontier=Frontier(2.,3.,.7,.9,.4,1))
            bot.frontier_queue=(Action("road",(0,)),)
            bot.cert_queue=();bot.last_certificate=(Action("city",(0,)),)
            parent.return_value=bot.last_certificate[0]
            v=SimpleNamespace(phase="main",turn=12,seat=0,offer=None)
            self.assertEqual(bot.choose(v),parent.return_value)
            self.assertEqual(bot.frontier_queue,())

    def test_expensive_unfunded_action_is_not_a_candidate(self):
        g=Game(23)
        g.buildings[0]=(0,1)
        v=replace(g.view(),phase="main",hand=COSTS["road"],scores=(3,3,2,2),
                  actions=(Action("end"),Action("road",(0,))))
        bot=SimpleNamespace(frontier=Frontier(1.,2.,.7,.9,.4,1))
        a=select(bot,v,Action("end"))
        self.assertTrue(not a or a[0].kind!="city")
