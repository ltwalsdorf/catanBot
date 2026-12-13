import unittest
from unittest.mock import patch
from planning_trade_defense import DefenseBot
from planning_robber_pressure import FEATURES,deny_last_build,policy,read_pressure,victim_stats
from simulator import COSTS,Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine


def candidate():
    weights=[0.]*len(FEATURES)
    weights[FEATURES.index("last_build_denial")]=.8
    cfg=RELEASE|{"architecture":"planning-robber-pressure-v1",
                 "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
                 "robber_pressure":{"weights":weights,"floor":.03}}
    return policy(23,0,cfg)


class RobberPressureTest(unittest.TestCase):
    def test_dual_legal_builds_cannot_both_be_denied_by_one_card(self):
        self.assertEqual(deny_last_build((1,1,1,2,3),(COSTS["city"],COSTS["settlement"])),0.)

    def test_weights_physical_copies_not_distinct_types(self):
        self.assertAlmostEqual(deny_last_build((0,0,0,2,4),(COSTS["city"],)),2/6)
        self.assertEqual(deny_last_build((0,0,0,2,3),(COSTS["city"],)),1.)
        self.assertEqual(deny_last_build((0,0,0,0,0),(COSTS["city"],)),0.)
        self.assertEqual(deny_last_build((1,1,0,1,2),(COSTS["city"],COSTS["settlement"])),0.)
        self.assertEqual(deny_last_build((0,0,0,2,4),()),0.)

    def test_posterior_average_not_true_hand(self):
        g=Game(87);g.phase="robber";g.resume_phase="main";nine(g,1)
        b=candidate()
        b.beliefs=lambda s:{(0,0,0,2,4):.75,(0,0,0,1,5):.25}
        self.assertAlmostEqual(victim_stats(b,g.view(),1)[0],.75*(2/6))
        # Hidden simulator card changes do not change the policy feature.
        g.transfer(None,1,bundle([0]*6))
        self.assertAlmostEqual(victim_stats(b,g.view(),1)[0],.75*(2/6))

    def test_reranker_chooses_a_real_legal_robber_move(self):
        g=Game(87);g.phase="robber";g.resume_phase="main";nine(g,1)
        g.transfer(None,1,bundle([3,3,4,4,4,4]))
        b=candidate()
        b.beliefs=lambda s:{(0,0,0,2,4):1.}
        original=next(a for a in g.legal_actions() if a.args[1] is None)
        with patch.object(DefenseBot,"choose",return_value=original),patch.object(b,"score",return_value=0.):
            a=b.choose(g.view())
        self.assertEqual(a.kind,"robber")
        self.assertEqual(a.args[1],1)
        self.assertIn(a,g.legal_actions())
        g.step(a)
        self.assertEqual(g.phase,"main")
        self.assertEqual(sum(g.players[0].cards),1)

    def test_no_change_outside_the_robber_phase(self):
        b=candidate();g=Game(101);g.phase="roll"
        self.assertEqual(b.choose(g.view()),Action("roll"))

    def test_reject_bad_checkpoint(self):
        with self.assertRaises(ValueError):
            read_pressure({"weights":[float("nan")]*len(FEATURES),"floor":.1})

if __name__=="__main__":unittest.main()
