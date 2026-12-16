"""Quote nested premiums only where the original terms and output stay legal."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from planning_premium_reply import ARCH, ACCEPT, configure, menu, policy
from simulator import Action, Game, bundle

CFG=dict(coverage=.2,demand=.1,gain=.015,reciprocity=-.35,max_cards=3)
ROOT=Path(__file__).resolve().parents[2]


class PremiumReplyTests(unittest.TestCase):
    def fixture(self, buyer=(3,0,2,2,2), ours=(0,0,0,1,2)):
        g=Game(922)
        g.phase="main";g.turn=12
        g.buildings[0]=(0,1);g.buildings[25]=(1,1)
        g.transfer(None,0,buyer)
        g.transfer(None,1,ours)
        g.step(Action("offer",(1,bundle([0]),bundle([4]))))
        b=SimpleNamespace(last_certificate=(),last_winning_quote=(),counter_seen=False,
                          reply=configure(CFG),beliefs=lambda q:{buyer:1.})
        return g,b

    def test_counter_preserves_negative_space_and_settles_exactly(self):
        g,b=self.fixture()
        options=menu(b,g.view(),ACCEPT)
        self.assertTrue(options)
        terms,original=g.view().offer,g.view().hand
        _,quote,_=options[0]
        self.assertEqual(quote.args[1],terms.take)
        self.assertTrue(all(x>=y for x,y in zip(quote.args[2],terms.give)))
        g.step(quote)
        g.step(ACCEPT)
        g.step(Action("confirm"))
        g.check_invariants()
        self.assertEqual(g.events[-1].kind,"trade")
        self.assertEqual(tuple(g.players[1].cards),
                         tuple(h-x+y for h,x,y in zip(original,quote.args[1],quote.args[2])))

    def test_proofs_and_nonexistent_premium_are_not_repriced(self):
        g,b=self.fixture()
        v=g.view()
        self.assertEqual(menu(b,v,ACCEPT,True),())
        b.counter_seen=True
        self.assertEqual(menu(b,v,ACCEPT),())
        b.counter_seen=False
        b.beliefs=lambda q:{(1,0,0,0,0):1.}
        self.assertEqual(menu(b,v,ACCEPT),())
        b.beliefs=lambda q:{(0,0,4,0,0):1.}
        self.assertEqual(menu(b,v,ACCEPT),())

    def test_posterior_not_optimistically_renormalized(self):
        g,b=self.fixture()
        b.beliefs=lambda q:{(3,0,2,2,2):.08,(1,0,0,2,2):.92}
        self.assertEqual(menu(b,g.view(),ACCEPT),())

    def test_architecture_and_parameter_validation(self):
        c=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        bot=policy(5,0,{**c,"architecture":ARCH,"premium_reply":CFG})
        self.assertEqual(bot.finish,policy(5,0,c).finish)
        self.assertEqual(bot.max_pay,c["winning_offer"]["max_pay"])
        for invalid in ({"coverage":True},{"gain":float("inf")},{"max_cards":1}):
            with self.assertRaises(ValueError):
                configure({**CFG,**invalid})


if __name__=="__main__":
    unittest.main()
