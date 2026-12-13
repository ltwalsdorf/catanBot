import unittest
from dataclasses import replace
from unittest.mock import patch

from board import NEIGHBORS
from planning_bank_conversion import FEATURES,certain_win,choices,policy,read_bank
from planning_trade_defense import DefenseBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine


def candidate(weights=None):
    config=RELEASE|{"architecture":"planning-bank-conversion-v1",
        "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
        "bank_conversion":{"weights":weights or [0.]*len(FEATURES),"floor":.04}}
    b=policy(23,0,config)
    b.tracker=None
    return b


def bank_position(rate):
    g=Game(273)
    g.phase="main"
    nine(g,0)
    v=next(v for v,p in enumerate(g.buildings) if p==(0,1))
    g.board=replace(g.board,ports=((v,NEIGHBORS[v][0],0 if rate==2 else None),) if rate<4 else ())
    g.transfer(None,0,bundle([0]*rate+[3,3,4,4]))
    assert g.rate(0,0)==rate
    return g


class BankConversionTest(unittest.TestCase):
    def test_certain_win_is_a_real_bank_and_build_sequence_at_every_rate(self):
        for rate in (2,3,4):
            with self.subTest(rate=rate):
                g=bank_position(rate)
                bot=candidate()
                self.assertEqual(bot.choose(g.view()),Action("bank",(0,4)))
                g.step(bot.choose(g.view()))
                city=bot.choose(g.view())
                self.assertEqual(city.kind,"city")
                g.step(city)
                self.assertEqual(g.winner,0)

    def test_already_legal_win_precedes_a_bank_action(self):
        g=bank_position(2)
        g.transfer(None,0,bundle([4]))
        b=candidate([.5]+[0.]*(len(FEATURES)-1))
        self.assertIsNone(certain_win(b,g.view()))
        self.assertEqual(b.choose(g.view()).kind,"city")

    def test_empty_ore_bank_and_city_cap_are_not_certain_wins(self):
        g=bank_position(4)
        g.transfer(None,1,bundle([4]*17))
        self.assertNotIn(Action("bank",(0,4)),g.legal_actions())
        b=candidate()
        self.assertIsNone(certain_win(b,g.view()))
        g=bank_position(4)
        a,bld,c=[i for i,building in enumerate(g.buildings) if building==(0,1)]
        g.buildings[a]=(0,2)
        g.buildings[bld]=None
        self.assertEqual(g.score(0),9)
        self.assertIsNone(certain_win(b,g.view()))

    def test_do_not_change_a_player_offer_decision(self):
        g=bank_position(2)
        b=candidate([.5]+[0.]*(len(FEATURES)-1))
        g.transfer(None,1,bundle([2]))
        g.step(Action("offer",(1,bundle([0]),bundle([2]))))
        with patch.object(DefenseBot,"choose",return_value=Action("reject")):
            self.assertFalse(choices(b,g.view(),Action("end")))
            self.assertEqual(b.choose(g.view()),Action("reject"))

    def test_requires_finite_valid_coefficients(self):
        with self.assertRaises(ValueError):
            read_bank({"weights":[float("inf")]+[0.]*(len(FEATURES)-1),"floor":0.})
        with self.assertRaises(ValueError):
            read_bank({"weights":[0.]*len(FEATURES),"floor":-.1})


if __name__=="__main__":unittest.main()
