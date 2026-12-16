import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from planning_city_liquidity import ARCH,FEATURES,BUY,END,configure,eligible,forecast,policy
from planning_winning_offer import policy as baseline
from run import Simulation

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class CityLiquidityTests(TestCase):
    def test_known_four_roll_probability_and_no_seven_mass(self):
        mixed=((5,1,1),(25,0,0))
        base=(30/36)**4
        self.assertAlmostEqual(forecast(mixed,0,0),base)
        self.assertAlmostEqual(forecast(mixed,1,1),base-(25/36)**4)
        self.assertEqual(forecast(((30,1,0),),0,1),0)

    def test_does_not_override_certified_or_legal_city(self):
        b=SimpleNamespace(last_certificate=(),last_winning_quote=())
        v=SimpleNamespace(phase='main',seat=0,offer=None,actions=(BUY,END),scores=(4,5,3,4),
                          buildings=((0,1),),hand=(0,0,1,2,2))
        self.assertTrue(eligible(b,v,BUY,False))
        self.assertFalse(eligible(b,v,BUY,True))
        self.assertFalse(eligible(b,v,END,False))
        v.hand=(0,0,1,2,3)
        self.assertFalse(eligible(b,v,BUY,False))

    def test_disabled_policy_matches_reference(self):
        self.assertRaises(ValueError,configure,{"weights":[],"floor":.04})
        cfg={**C,"architecture":ARCH,"city_liquidity":{"weights":[0.]*len(FEATURES),"floor":.02}}
        seed=15667516
        sims=[Simulation(seed,[p(seed*4+s,s,c) for s in range(4)],resource_observers=True)
              for p,c in ((policy,cfg),(baseline,C))]
        for _ in range(20000):
            left,right=(b.choose(v) for b,v in [g.decision() for g in sims])
            self.assertEqual(left,right)
            for s in sims:s.advance(left)
            if sims[0].game.winner is not None:
                self.assertEqual(sims[0].game.winner,sims[1].game.winner)
                return
        self.fail("Unfinished identity game")
