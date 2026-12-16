"""Regression checks for legal timing, bank scarcity and feature agreement."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from planning_plenty_timing import ARCH, FEATURES, options, configure, policy
from planning_winning_offer import WinningOfferBot
from simulator import Action, Game
from board import INCIDENT

CONFIG=(Path(__file__).resolve().parents[2] / 'experiments')/"challengers/091/challenger-91-route-delta.json"

class PlentyTimingTest(unittest.TestCase):
    def game(self,phase="main"):
        g=Game(113777);g.turn=24;g.phase=phase
        g.buildings[0]=(0,1);g.roads[INCIDENT[0][0]]=0
        g.players[0].cards=[0,0,0,2,1];g.bank=[0,18,19,17,18]
        g.players[1].cards=[19,1,0,0,0]
        g.players[0].development=[("plenty",14)]
        return g
    def bot(self):
        c=json.loads(CONFIG.read_text())["incumbent_config"]
        c.update(architecture=ARCH,plenty_timing={"weights":[1.]+[0.]*(len(FEATURES)-1),"floor":.03,"mode":"any"})
        return policy(5,0,c)
    def test_bank_availability_and_city_gain(self):
        g=self.game();b=self.bot();v=g.view()
        z=options(b,v,Action("end"),-1)
        self.assertTrue(z)
        self.assertTrue(all(a.kind=="plenty" and a.args[0]==0 and a in v.actions for a,_,_ in z))
        target=next(f for a,f,_ in z if a.args==(0,0,0,0,2))
        self.assertEqual(len(FEATURES),len(target))
        self.assertEqual(1.,target[9])
        self.assertEqual((),options(b,self.game("roll").view(),Action("roll"),-1))
    def test_ordinary_turn_and_preserved_certified_action(self):
        g=self.game();b=self.bot();v=g.view()
        def anchor(s,_):s.last_winning_quote=();s.last_certificate=();return Action("end")
        with patch.object(WinningOfferBot,"choose",anchor):
            self.assertEqual(b.choose(v).kind,"plenty")
            self.assertEqual(b.choose(v),Action("end"))
        b=self.bot();b.cert_turn=v.turn;b.cert_queue=(Action("end"),)
        with patch.object(WinningOfferBot,"choose",anchor):
            self.assertEqual(b.choose(v),Action("end"))
        self.assertEqual((),b.last_plenty)
    def test_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            configure({"weights":[float("inf")]*len(FEATURES),"floor":.02,"mode":"any"})
