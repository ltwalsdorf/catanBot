from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from planning_trade_sequence import TradeSequenceBot,settings,package,OFFER,REJECT,END
from planning_winning_offer import WinningOfferBot
from simulator import Action,Offer,bundle,COSTS

class TradeSequenceTests(TestCase):
    def test_early_and_late_preserve_same_original_package(self):
        build=Action("city",(3,))
        q=Action("offer",(1,bundle([0]),bundle([2])))
        v=NS(turn=12,offer=None,actions=(build,OFFER,END),hand=(1,0,0,2,3))
        for order in ("early","late"):
            b=TradeSequenceBot.__new__(TradeSequenceBot);b.sequence=(order,0.)
            b.pending_package=None;b.cert_queue=();b.last_certificate=();b.last_winning_quote=()
            with patch.object(WinningOfferBot,"choose",return_value=build),patch("planning_trade_sequence.package",return_value=(q,.5)):
                self.assertEqual(b.choose(v),q if order=="early" else build)
                self.assertEqual(b.choose(v),build if order=="early" else q)
                self.assertIsNone(b.pending_package)

    def test_proof_trumps_pending_package(self):
        cert=Action("city",(3,));build=Action("city",(2,))
        b=TradeSequenceBot.__new__(TradeSequenceBot)
        b.pending_package=(12,build,OFFER);b.cert_queue=(cert,);b.cert_turn=12
        with patch.object(WinningOfferBot,"choose",return_value=cert):
            self.assertEqual(cert,b.choose(NS(turn=12,actions=(cert,build))))
        self.assertIsNone(b.pending_package)

    def test_cannot_spend_build_reserve_on_quote(self):
        a=Action("city",(3,));q=Action("offer",(1,bundle([4]),bundle([2])))
        v=NS(seat=0,turn=12,offer=None,phase="main",actions=(OFFER,a),
             scores=(5,6,6,6),hand=COSTS["city"])
        b=NS(last_offer=-1,offers=lambda _: [(5.,q)],score=lambda *_:0.)
        # Even a hypothetical quote with inflated projected holdings cannot
        # bypass the same-state reserve check.
        with patch("planning_trade_sequence.after_build",return_value=NS(actions=(OFFER,END),hand=bundle([4]))):
            self.assertIsNone(package(b,v,a,0.))

    def test_checkpoint_ranges(self):
        self.assertEqual(settings(dict(order="early",margin=.65)),("early",.65))
        for x in (dict(order="other",margin=0),dict(order="late",margin=float("nan"))):
            with self.assertRaises(ValueError):settings(x)
