import json
from pathlib import Path
import unittest

from planning_award_pivot import ARCH,config,distribution,policy,race
from run import Simulation


class AwardPivotTest(unittest.TestCase):
    def test_distribution_is_normalized_and_respects_supply(self):
        for p in (0,.45,.92,1.):
            for cap in range(4):
                f=distribution(p,cap)
                self.assertAlmostEqual(sum(f),1.)
                self.assertEqual(sum(f[cap+1:]),0.)

    def test_tied_end_counts_credit_incumbent_only(self):
        stationary=[(1.,0.,0.,0.)]*4
        counts=(4,5,1,1)
        self.assertEqual(race(counts,stationary,0,0,5,5),1.)
        self.assertEqual(race(counts,stationary,1,0,5,5),0.)
        self.assertEqual(race(counts,stationary,None,0,5,5),0.)
        self.assertEqual(race(counts,stationary,None,0,5,6),1.)

    def test_increasing_focal_count_cannot_reduce_chance(self):
        future=[distribution(p,3) for p in (.22,.12,.50,.86)]
        for holder in (None,0,1,2,3):
            k=[race((2,4,3,2),future,holder,0,5,n) for n in range(2,10)]
            self.assertEqual(k,sorted(k))

    def test_noop_full_game_matches_champion(self):
        live=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_bytes())
        alt={**live,"architecture":ARCH,"award_pivot":{"mode":"pivot","scale":0.}}
        seed=24954071
        def simulation(c):
            return Simulation(seed,[policy(seed*4+i,i,c if i==2 else live) for i in range(4)],
                              resource_observers=True)
        a,b=simulation(live),simulation(alt)
        for _ in range(8000):
            if a.game.winner is not None:
                self.assertEqual(a.game.winner,b.game.winner)
                self.assertEqual(a.actions,b.actions)
                break
            xa,va=a.decision();xb,vb=b.decision()
            pa,pb=xa.choose(va),xb.choose(vb)
            self.assertEqual(pa,pb)
            a.advance(pa);b.advance(pb)
        else:self.fail("Unfinished test game")

    def test_validation_rejects_bad_coefficients(self):
        for k in ({"mode":"joint","scale":True},{"mode":"x","scale":1},
                  {"mode":"road","scale":float("nan")},{"mode":"joint","scale":8.1}):
            with self.assertRaises(ValueError):
                config(k)
