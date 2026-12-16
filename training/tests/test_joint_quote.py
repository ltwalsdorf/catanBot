import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_joint_quote import ARCH, FEATURES, configure, policy, rectangle
from planning_winning_offer import policy as baseline
from run import Simulation
from simulator import Action, bundle, COSTS

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())


class JointQuoteTests(TestCase):
    def test_rectangle_preserves_same_offer_slot_and_changes_only_orthogonal_axes(self):
        give,take=bundle([0]),bundle([4])
        a=Action("offer",(1,give,take))
        v=SimpleNamespace(phase="main",offer=None,turn=4,seat=0,hand=bundle([0,2,3]),
                          scores=(4,4,4,8),actions=(Action("offer"),),
                          hand_sizes=(3,5,5,5),development_remaining=2)
        b=SimpleNamespace(last_certificate=(),last_winning_quote=())
        def stats(bot,view,seat,payment,options,c):
            return {t:(.42,.16,.05,1.,sum(t)-1,.30+sum(t)*.01) for t in options}
        with patch("planning_joint_quote.possible_builds",return_value=("city",)), \
                patch("planning_joint_quote.risk_rows",side_effect=stats):
            goal,rows=rectangle(b,v,a,3,False)
            expected=rows[3][0].args[-1]
            self.assertIn(goal,COSTS)
            self.assertEqual([r[0].args for r in rows],[(1,give,take),(2,give,take),
                                                      (1,give,expected),(2,give,expected)])
            self.assertEqual(sum(expected),2)
            self.assertEqual(rows[3][1][8],1)
            self.assertEqual(rectangle(b,v,a,4,False),())
            self.assertEqual(rectangle(b,v,a,3,True),())
            b.last_winning_quote=(a,)
            self.assertEqual(rectangle(b,v,a,3,False),())

    def test_checkpoint_and_empty_deviation(self):
        with self.assertRaises(ValueError):
            configure({"weights":[],"floor":.03})
        with self.assertRaises(ValueError):
            configure({"weights":[0.]*len(FEATURES),"floor":True})
        cfg={**C,"architecture":ARCH,"joint_quote":{"weights":[0.]*len(FEATURES),"floor":.02}}
        seed=15467516
        sims=[Simulation(seed,[p(seed*4+s,s,c) for s in range(4)],resource_observers=True)
              for p,c in ((policy,cfg),(baseline,C))]
        for _ in range(20000):
            left,right=(b.choose(v) for b,v in [g.decision() for g in sims])
            self.assertEqual(left,right)
            for s in sims:
                s.advance(left)
            if sims[0].game.winner is not None:
                self.assertEqual(sims[0].game.winner,sims[1].game.winner)
                return
        self.fail("Unfinished identity game")
