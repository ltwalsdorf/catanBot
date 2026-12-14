from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as NS
from planning_deck_blind_buy import DeckBlindBot,BUY,CONTEXTS,choose_pair,selection,read
from planning_winning_offer import WinningOfferBot
from simulator import Action

class DeckBlindBuyTests(TestCase):
    def test_ambiguous_holds_and_orientation(self):
        x=(1.,0.)+(0.,)*(len(CONTEXTS)-2)
        for y,expected in ((.07,1),(-.07,-1),(.01,0)):
            result,value=selection((y,)+(0.,)*(len(CONTEXTS)-1),x,.03)
            self.assertEqual((result,value),(expected,y))

    def test_certificate_precedes_tactical_replacement(self):
        a=Action("road",(7,));b=DeckBlindBot.__new__(DeckBlindBot)
        b.cert_queue=(a,);b.cert_turn=18;b.last_edit_turn=None
        with patch.object(WinningOfferBot,"choose",return_value=a),patch(
                "planning_deck_blind_buy.choose_pair",return_value=None) as choose:
            v=NS(turn=18,actions=(a,BUY))
            self.assertEqual(b.choose(v),a)
            choose.assert_called_once_with(b,v,a,True)
        self.assertIsNone(b.deck_info)

    def test_cannot_replace_reasoned_trade_or_win(self):
        b=NS(last_certificate=(),last_winning_quote=())
        v=NS(seat=0,offer=None,phase="main",scores=(4,5,6,4),actions=(BUY,),turn=12)
        self.assertIsNone(choose_pair(b,v,Action("offer",(1,))))
        b.last_certificate=(BUY,)
        self.assertIsNone(choose_pair(b,v,BUY))

    def test_checkpoint_shape(self):
        w=[0.]*len(CONTEXTS)
        self.assertEqual(read(dict(weights=w,floor=.03)),(tuple(w),.03))
        for bad in ([1.,2.],[float("nan")]*len(CONTEXTS)):
            with self.assertRaises(ValueError):read(dict(weights=bad,floor=.03))
