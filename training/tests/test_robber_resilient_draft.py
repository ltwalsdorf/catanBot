"""Opening stress uses public tile identity and only legal placements."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from board import TILES
from planning_robber_resilient_draft import ARCH, block_risk, configure, policy, shocks
from simulator import Game

ROOT=Path(__file__).resolve().parents[2]
CFG=dict(stress=2.2,tail=.65,scope="both")


class RobberResilientDraftTests(unittest.TestCase):
    def test_shared_hex_is_one_shock_not_two_independent_ones(self):
        g=Game(37)
        t=next(i for i,n in enumerate(g.board.numbers) if n==6)
        a,b=TILES[t][0],TILES[t][2]
        s=shocks(g.board,a,b)
        seen=[x for x in s if x[0]==t]
        self.assertEqual(len(seen),1)
        self.assertEqual(seen[0][1],10)
        self.assertGreater(seen[0][-1],0.)
        self.assertEqual(s,shocks(g.board,b,a))
        enemy=(0,)*len(TILES)
        self.assertAlmostEqual(block_risk(g.board,a,b,enemy,1.),max(x[-1] for x in s))
        self.assertLessEqual(block_risk(g.board,a,b,enemy,0.),block_risk(g.board,a,b,enemy,1.))

    def config(self):
        return json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())

    def test_zero_stress_and_second_only_keep_champion_first_pick(self):
        g=Game(183);c=self.config();v=g.view()
        anchor=policy(8,0,c).choose(v)
        for s in ({**CFG,"stress":0.},{**CFG,"scope":"second"}):
            b=policy(8,0,{**c,"architecture":ARCH,"draft_stress":s})
            self.assertEqual(b.choose(v),anchor)

    def test_every_changed_opening_action_is_legal_and_reduces_risk(self):
        c=self.config()
        altered=0
        for seed in range(32):
            g=Game(145+seed);v=g.view()
            b=policy(8,0,{**c,"architecture":ARCH,"draft_stress":{**CFG,"stress":3.}})
            a=b.choose(v)
            g.validate(a)
            if b.last_stress:
                old,new,gain,risk_drop,prior=b.last_stress
                self.assertEqual(a,new)
                g.validate(old)
                self.assertGreater(gain,0.)
                self.assertGreater(risk_drop,0.)
                shadow=deepcopy(g); shadow.step(a); shadow.check_invariants()
                altered+=1
        self.assertGreater(altered,0)

    def test_invalid_weights(self):
        for k,v in (("stress",float("inf")),("tail",9),("scope","always")):
            with self.assertRaises(ValueError):
                configure({**CFG,k:v})


if __name__=="__main__":unittest.main()
