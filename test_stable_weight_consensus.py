import json
from pathlib import Path
from unittest import TestCase

from train_stable_weight_consensus import candidates,consensus,rank,AXES,PANELS

class ConsensusTest(TestCase):
    def test_symmetric_profiles_cancel_and_protected_settings_remain(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        pop=candidates(c)
        self.assertEqual(len(pop),8)
        scores={k:{"mass":1. if k in ("---","+++") else 0.} for k in pop}
        model,w=consensus(c,pop,scores)
        self.assertAlmostEqual(sum(w.values()),.70)
        for axis in AXES:
            for path in axis:
                g,k=path.split(".")
                self.assertAlmostEqual(model[g][k],c[g][k],places=6)
        for k in ("winning_offer","commit_finish","trade_defense","architecture"):
            self.assertEqual(model[k],c[k])

    def test_mass_requires_repeatability_and_strict_guard(self):
        base=[[i,2,4,0,20] for i in range(12)]
        bad=[[i,3 if i<6 else 1,4,0,20] for i in range(12)]
        good=[[i,3,4,0,20] for i in range(12)]
        # Good ordinary performance does not rescue a bad strict panel.
        nominal=rank({"incumbent":base,"unstable":bad,"steady":good,"bad-strict":good},
                     {"incumbent":base,"unstable":base,"steady":base,"bad-strict":bad[:6]+
                      [[i,0,4,0,20] for i in range(6,12)]},("unstable","steady","bad-strict"))
        self.assertEqual(nominal["unstable"]["mass"],0.)
        self.assertGreater(nominal["steady"]["mass"],0.)
        self.assertEqual(nominal["bad-strict"]["mass"],0.)

    def test_whole_boards_disjoint(self):
        ranges=[set(range(s,s+n)) for s,n,_ in PANELS.values()]
        self.assertEqual(sum(map(len,ranges)),len(set.union(*ranges)))
