from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_build_swap import BuildSwapBot,FEATURES,configure,pair
from planning_winning_offer import WinningOfferBot
from simulator import Action

CITY=Action("city",(4,))
SETTLEMENT=Action("settlement",(10,))
W=[1.]+[0.]*(len(FEATURES)-1)
def view():
    return SimpleNamespace(turn=0,seat=0,scores=(6,4,5,4),offer=None,
                           phase="main",actions=(CITY,SETTLEMENT))

class TestBuildSwap(TestCase):
    def test_validates_exact_ordered_support(self):
        self.assertEqual(configure({"heads":{"city":W},"floor":.1})[0]["city"],tuple(W))
        for head in ({"bank":W},{"city":[]},{"settlement":[float("nan")]*len(FEATURES)}):
            with self.assertRaises(ValueError):configure({"heads":head,"floor":.1})

    def test_unsupported_inverse_uses_original(self):
        bot=object.__new__(BuildSwapBot)
        bot.build_swap=configure({"heads":{"city":W},"floor":.1})
        bot.cert_queue=();bot.swapped_at=None;bot.exposed=0
        v=view()
        with patch.object(WinningOfferBot,"choose",return_value=SETTLEMENT), \
             patch("planning_build_swap.pair") as p:
            self.assertEqual(bot.choose(v),SETTLEMENT)
            p.assert_not_called()
        with patch.object(WinningOfferBot,"choose",return_value=CITY), \
             patch("planning_build_swap.pair",return_value=(SETTLEMENT,W)):
            self.assertEqual(bot.choose(v),SETTLEMENT)
            self.assertEqual(bot.choose(v),CITY)

    def test_precise_comparison_only_when_both_legal_and_no_cert(self):
        bot=SimpleNamespace(last_certificate=(),last_winning_quote=(),score=lambda v,a:3)
        v=view()
        with patch("planning_build_swap.initial"),patch("planning_build_swap.successor"), \
             patch("planning_build_swap.score",return_value=7), \
             patch("planning_build_swap.vector",return_value=(0.,)*48):
            a,x=pair(bot,v,CITY)
            self.assertEqual(a,SETTLEMENT)
            self.assertEqual(len(x),len(FEATURES))
            self.assertIsNone(pair(bot,v,CITY,True))
            v.actions=(CITY,)
            self.assertIsNone(pair(bot,v,CITY))

    def test_fit_retains_only_measured_positive_directions(self):
        from fit_build_swap import fit
        class Pool:
            def map(self,*args,**kwargs):
                return ()
        a=SimpleNamespace(smoke=True,output=None)
        case=[12,"city","settlement",W,[[0,-2,1]]*3,[[1,2,1]]*3]
        r={"rollout_samples":[[100+i,i,0,False,[case]] for i in range(24)]}
        with patch("fit_build_swap.save"):
            result=fit(Pool(),a,r)
        self.assertTrue(result)
        self.assertTrue(all(set(heads)=={"city"} for heads in result.values()))
        self.assertEqual(r["fit_diagnostics"]["directions"]["settlement"]["held"],0)
