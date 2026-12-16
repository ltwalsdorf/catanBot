import json
from pathlib import Path
import unittest
from specialist_interactions import MODULES,FIXED,build,finalists,ranks,fingerprint

class SpecialistInteractionsTests(unittest.TestCase):
    def setUp(self):
        self.ref=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())

    def test_protected_blocks_never_change_and_same_module_conflicts(self):
        q=build(self.ref,["draft-wide","dev-patient","market-selective"])
        self.assertNotEqual(fingerprint(self.ref),fingerprint(q))
        for k in FIXED:self.assertEqual(q[k],self.ref[k])
        self.assertEqual(q["snake"]["forecast"],1.66)
        self.assertEqual(q["cards"]["monopoly"],0)
        self.assertEqual(self.ref["cards"]["plenty"],1.55416)
        with self.assertRaises(ValueError):build(self.ref,["draft-wide","draft-engine"])

    def test_factorial_includes_every_contributing_solo(self):
        order=list(MODULES)
        q=dict(finalists(self.ref,order))
        for a,b in (("draft-wide","dev-patient"),("draft-wide","market-target"),
                    ("dev-patient","market-target")):
            self.assertIn(a+"+"+b,q)
        self.assertIn("draft-wide+dev-patient+market-target",q)
        self.assertEqual(len(q),7)

    def test_strict_may_inspect_but_not_rescue_selection(self):
        d={"incumbent":[[1,1,4,0,20]],"foo":[[1,1,4,0,20]]}
        strong={"incumbent":[[1,1,4,0,20]],"foo":[[1,2,4,0,20]]}
        self.assertFalse(ranks({"mixed":d,"strict":strong,"mirror":strong},["foo"],True)["foo"]["eligible"])
        self.assertTrue(ranks({"mixed":strong,"strict":d,"mirror":d},["foo"],True)["foo"]["eligible"])

if __name__=="__main__":unittest.main()
