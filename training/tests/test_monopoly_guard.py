from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_monopoly_guard import MonopolyGuardBot,configure,exposure,held_probability,public_risk
from planning_winning_offer import WinningOfferBot
from simulator import Action,Game

class MonopolyGuardTests(TestCase):
    def test_exchangeable_card_mass(self):
        self.assertAlmostEqual(held_probability(20,2,1),.1)
        self.assertAlmostEqual(held_probability(20,2,2),1.-153/190)
        self.assertEqual(held_probability(10,0,4),0.)
        self.assertEqual(held_probability(2,2,1),1.)

    def test_public_exhaustion_and_no_eligible_rival_cards(self):
        v=replace(Game(161).view(),development_sizes=(1,1,0,0),development=(("monopoly",1),),development_remaining=21)
        b=SimpleNamespace(monopoly_spent=1,beliefs=lambda q:{})
        self.assertEqual(public_risk(b,v),())
        b.monopoly_spent=0
        self.assertEqual(len(public_risk(b,v)),1)
        self.assertEqual(public_risk(b,replace(v,development_sizes=(1,0,0,0))),())

    def test_bank_conservation_changes_selected_resource_exposure(self):
        p=((.4,(0,)*5),)
        self.assertGreater(exposure((4,0,0,0,0),(8,19,19,19,19),p,True),
                           exposure((4,0,0,0,0),(15,5,19,19,19),p,True))
        self.assertEqual(exposure((4,0,0,0,0),(9,)*5,(),True),0.)
        with self.assertRaises(ValueError):configure(dict(conditioned=True,mix=5.1,floor=.075))

    def test_proof_move_not_replaced(self):
        a=Action("bank",(0,1));b=MonopolyGuardBot.__new__(MonopolyGuardBot)
        b.cert_queue=[a];b.cert_turn=19;b.guard_turn=None
        v=SimpleNamespace(turn=19,actions=(a,))
        with patch.object(WinningOfferBot,"choose",return_value=a),patch("planning_monopoly_guard.public_risk") as risk:
            self.assertEqual(b.choose(v),a)
            risk.assert_not_called()
