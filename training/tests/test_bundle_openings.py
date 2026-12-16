from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_bundle_openings import BundleOpenBot,candidate_bundles,configure,quotes
from planning_winning_offer import WinningOfferBot
from simulator import Action,COSTS,covers,bundle

CFG=dict(scale=1.4,min_afford=.17,min_close=.095,risk=2.4,allow_buy=False,premium=True)

class TestBundleOpenings(TestCase):
    def test_concrete_two_card_unlock_with_no_net_loss(self):
        v=SimpleNamespace(hand=(2,1,0,0,1))
        rows=candidate_bundles(v,("settlement",),False,True)
        self.assertTrue(rows)
        for give,take,after,goals in rows:
            self.assertEqual(sum(give),2)
            self.assertGreaterEqual(sum(take),2)
            self.assertFalse(any(a and b for a,b in zip(give,take)))
            self.assertTrue(covers(v.hand,give))
            self.assertTrue(covers(after,COSTS["settlement"]))
            self.assertIn("settlement",goals)
            self.assertTrue(take[2] and take[3])
        self.assertTrue(any(sum(take)==3 for _,take,_,_ in rows))

    def test_forego_when_can_already_build(self):
        v=SimpleNamespace(hand=(3,2,1,1,1))
        self.assertEqual(candidate_bundles(v,("settlement",),True,True),())

    def test_config(self):
        self.assertEqual(configure(CFG)[-1],True)
        for z in (dict(premium=1),dict(min_afford=.02),dict(risk=float("nan")),dict(scale=-1)):
            with self.assertRaises(ValueError):configure({**CFG,**z})

    def test_exact_winning_quote_does_not_claim_bundle_credit(self):
        b=object.__new__(BundleOpenBot)
        a=Action("offer",(1,bundle([0,4]),bundle([2,3])))
        b.last_certificate=()
        b.last_winning_quote=(a,)
        def choose(bot,v):
            bot.bundle_options[a]=(.5,)*9
            return a
        with patch.object(WinningOfferBot,"choose",choose):
            self.assertEqual(b.choose(None),a)
            self.assertEqual(b.last_bundle,())
            b.last_winning_quote=()
            self.assertEqual(b.choose(None),a)
            self.assertEqual(b.last_bundle[0],a)
