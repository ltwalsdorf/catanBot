"""Keep proof paths and real point opportunities while denying asymmetric trades."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from planning_reciprocal_tempo import ARCH, configure, policy, terms, value
from simulator import Action, Game, bundle

ROOT=Path(__file__).resolve().parents[2]
CFG=dict(floor=.4,rival=1.18,retention=.55,lead=.55,scope="all")


class ReciprocalTempoTests(unittest.TestCase):
    def setup_offer(self,actual=(2,0,0,2,2),give=(0,),take=(4,),ours=(1,0,1,0,2)):
        g=Game(922)
        g.phase="main";g.turn=12
        g.buildings[0]=(0,1);g.buildings[25]=(1,1)
        g.transfer(None,0,actual)
        g.transfer(None,1,ours)
        g.step(Action("offer",(1,bundle(give),bundle(take))))
        # The unit fixture gives an exact hypothetical posterior; the runtime
        # obtains its probabilities only from the resource tracker.
        b=SimpleNamespace(last_certificate=(),last_winning_quote=(),
                          reciprocal=configure(CFG),beliefs=lambda q:{actual:1})
        return g,b

    def test_denies_direct_city_credit_and_preserves_certificates(self):
        g,b=self.setup_offer()
        v=g.view()
        outcome=terms(b,v,Action("accept"),False)
        self.assertTrue(outcome)
        self.assertEqual(outcome[0],Action("reject"))
        self.assertGreater(outcome[3],outcome[2])
        g.validate(outcome[0])
        self.assertEqual(terms(b,v,Action("accept"),True),())
        b.last_certificate=(Action("city",(0,)),)
        self.assertEqual(terms(b,v,Action("accept"),False),())

    def test_keep_immediate_point_build_or_decline_no_executable_posterior(self):
        g,b=self.setup_offer((2,0,0,3,3),(3,),(0,),(2,0,0,1,3))
        self.assertEqual(terms(b,g.view(),Action("accept"),False),())
        g,b=self.setup_offer()
        b.beliefs=lambda _: {(2,0,0,0,0):1.}
        self.assertEqual(terms(b,g.view(),Action("accept"),False),())

    def test_passive_roll_blend_does_not_value_unavailable_project(self):
        self.assertEqual(value((4,4,4,4,4),(),()),0.)
        g=(("city",5.),)
        hand=(0,0,0,2,2)
        self.assertGreater(value(hand,g,(((0,0,0,0,1),36),)),value(hand,g,()))

    def test_config_validation_and_exact_finish_parameters(self):
        c=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        bot=policy(5,0,{**c,"architecture":ARCH,"reciprocal_tempo":CFG})
        self.assertEqual(bot.finish,policy(5,0,c).finish)
        self.assertEqual(bot.max_pay,c["winning_offer"]["max_pay"])
        with self.assertRaises(ValueError):
            configure({**CFG,"retention":float("nan")})


if __name__=="__main__":unittest.main()
