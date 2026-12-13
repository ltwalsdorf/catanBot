from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import patch
from planning_deck_finish import FEATURES,candidates,chance,policy
from planning_winning_offer import WinningOfferBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine


def position(cards):
    g=Game(875801);g.phase="main";g.turn=4
    nine(g,0);g.transfer(None,0,cards)
    return g


class DeckFinishTests(unittest.TestCase):
    def test_finite_population_is_not_replacement(self):
        self.assertAlmostEqual(chance(10,2,2,1),17/45)
        self.assertAlmostEqual(chance(10,2,2,2),1/45)
        self.assertEqual(chance(10,2,1,2),0.)
        self.assertEqual(chance(10,2,0,0),1.)

    def test_bank_then_buy_replays_with_a_passive_point(self):
        g=position(bundle([0]*5+[2,4]))
        options=candidates(g.view(),Counter(),Action("end"))
        plan=next(line for line,_,_ in options
                  if tuple(a.kind for a in line)==("bank","buy"))
        self.assertEqual(plan[0].args,(0,3))
        g.deck.remove("point");g.deck.append("point")
        for a in plan:g.validate(a);g.step(a);g.check_invariants()
        self.assertEqual(g.winner,0)

    def test_two_purchases_keep_new_card_locked_and_allow_early_finish(self):
        g=position(bundle([2,2,3,3,4,4]))
        self.assertIn((Action("buy"),Action("buy")),[p for p,_,_ in candidates(g.view(),Counter(),Action("buy"))])
        w=[0.]*len(FEATURES);w[0]=1.;w[1]=1.
        b=policy(12,0,RELEASE|{"architecture":"planning-deck-finish-v1",
            "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
            "winning_offer":{"max_pay":3,"min_close":.12},
            "deck_finish":{"weights":w,"floor":.05,"bank":False,"buys":2}})
        for k in ("point","knight"):
            g.deck.remove(k);g.deck.append(k)
        b.last_winning_quote=()
        with patch.object(WinningOfferBot,"choose",return_value=Action("end")):
            a=b.choose(g.view());self.assertEqual(a.kind,"buy");g.step(a)
            self.assertNotIn(Action("knight"),g.legal_actions())
            self.assertIsNone(g.winner)
            a=b.choose(g.view());self.assertEqual(a.kind,"buy");g.step(a)
        self.assertEqual(g.winner,0)

    def test_hidden_deck_order_is_not_an_input(self):
        g=position(bundle([2,2,3,3,4,4]));r=deepcopy(g);r.deck.reverse()
        self.assertEqual(g.view(),r.view())
        self.assertEqual(candidates(g.view(),Counter(),Action("end")),candidates(r.view(),Counter(),Action("end")))
        g.phase="roll";self.assertEqual(candidates(g.view(),Counter(),Action("end")),())

if __name__=="__main__":unittest.main()
