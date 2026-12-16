import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from planning_counter_price import ARCH,FEATURES,configure,menu,policy
from simulator import Action,Game,bundle

class CounterPriceTests(unittest.TestCase):
    def setUp(self):
        g=Game(44);g.phase="main";g.turn=12
        want=bundle([0]);pay=bundle([1,1,1])
        g.transfer(None,1,want)
        g.transfer(None,0,pay)
        g.step(Action("offer",(1,bundle([1]),want)))
        self.g=g;self.a=Action("counter",(0,want,bundle([1,1])))
        self.bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),
              beliefs=lambda q:{pay:1.},own_value=lambda *a:1.,assess=lambda *a:(False,True))

    def test_nested_premium_never_charges_own_bot_extra_cards(self):
        g=self.g
        x,opts=menu(self.bot,g.view(),self.a)
        self.assertEqual(len(x),len(FEATURES))
        self.assertEqual([(a.args[1],sum(a.args[2])) for a,b in opts],[(bundle([0]),3)])
        g.validate(opts[0][0])
        low=menu(self.bot,g.view(),opts[0][0])[1]
        self.assertEqual([a for a,z in low],[self.a])
        self.assertEqual(menu(self.bot,g.view(),self.a,True),((),()))
        self.assertEqual(menu(self.bot,g.view(),Action("accept")),((),()))

    def test_reuses_defense_instead_of_offer_at_all_costs(self):
        self.bot.assess=lambda *a:(False,False)
        self.assertEqual(menu(self.bot,self.g.view(),self.a),((),()))

    def test_zero_head_preserves_inherited_response(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        c={"close":[0.]*len(FEATURES),"outcome":[0.]*len(FEATURES),"floor":.08,"weight":0.}
        a=policy(44,1,cfg)
        b=policy(44,1,{**cfg,"architecture":ARCH,"counter_price":c})
        self.assertEqual(a.choose(self.g.view()),b.choose(self.g.view()))
        c["close"][0]=float("inf")
        with self.assertRaises(ValueError):configure(c)

if __name__=="__main__":unittest.main()
