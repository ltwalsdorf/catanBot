"""Maritime alternatives may reduce the point denial from refusing a player offer."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from planning_maritime_denial import ARCH, ACCEPT, configure, compare, outside, policy
from simulator import Action, Game, bundle

CFG=dict(floor=.42,market=1.,tax=.14,point=0.)
ROOT=Path(__file__).resolve().parents[2]


class MaritimeDenialTests(unittest.TestCase):
    def test_exact_legal_project_through_bank(self):
        hand=(4,0,0,2,2); projects=(("city",5),)
        before,rival,point,_=outside(hand,(0,0,0,0,1),(4,4,4,4,4),projects,.14,0.)
        self.assertTrue(point)
        self.assertGreater(rival,before)
        self.assertEqual(outside(hand,(19,19,19,19,0),(4,4,4,4,4),projects,.14,0.)[:3],
                         (before,before,False))
        self.assertFalse(outside((3,0,0,2,2),(0,0,0,0,1),(4,4,4,4,4),projects,.14,0.)[2])
        self.assertTrue(outside((3,0,0,2,2),(0,0,0,0,1),(3,4,4,4,4),projects,.14,0.)[2])

    def setup_offer(self,buyer):
        g=Game(922)
        g.phase="main";g.turn=12
        g.buildings[0]=(0,1);g.buildings[25]=(1,1)
        g.transfer(None,0,buyer)
        g.transfer(None,1,(1,0,1,0,2))
        g.step(Action("offer",(1,bundle([0]),bundle([4]))))
        b=SimpleNamespace(last_certificate=(),last_winning_quote=(),counter_seen=False,
                          maritime=configure(CFG),beliefs=lambda q:{buyer:1.})
        return g,b

    def test_both_worlds_are_scored_with_same_bank(self):
        g,b=self.setup_offer((4,0,0,2,2))
        bank=tuple(g.bank)
        estimate=compare(b,g.view(),ACCEPT)
        self.assertTrue(estimate)
        self.assertGreater(estimate[1],estimate[2])
        self.assertEqual(estimate[4],1.)
        self.assertEqual(tuple(g.bank),bank)
        g,b=self.setup_offer((2,0,0,2,2))
        self.assertEqual(compare(b,g.view(),ACCEPT)[4],0.)

    def test_bound_and_protected_state(self):
        g,b=self.setup_offer((4,0,0,2,2))
        self.assertEqual(compare(b,g.view(),ACCEPT,True),())
        b.counter_seen=True
        self.assertEqual(compare(b,g.view(),ACCEPT),())
        c=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        bot=policy(5,0,{**c,"architecture":ARCH,"maritime_denial":CFG})
        self.assertEqual(bot.finish,policy(5,0,c).finish)
        with self.assertRaises(ValueError):configure({**CFG,"market":1.01})
        with self.assertRaises(ValueError):configure({**CFG,"tax":True})


if __name__=="__main__":unittest.main()
