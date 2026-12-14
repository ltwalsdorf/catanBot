import json
from pathlib import Path
from unittest import TestCase
from train_interaction_surface import GRID,PAIRS,model,name,surface

class InteractionSurfaceTests(TestCase):
    def test_explicit_corner_interaction_not_absorbed_by_linear_curve(self):
        def make(pair):
            return {name(pair,x,y):[[100+i,int(1+x*y),4,0,24] for i in range(12)] for x,y in GRID}
        g=surface({k:make("growth") for k in ("mixed","strict")},"growth")
        self.assertGreater(g["full"][4],.20)
        self.assertEqual(g["additive"][4],0)
        self.assertGreater(g["distance"],.5)
        self.assertTrue(all(x>0 for x in g["fold_interaction"]))

    def test_exact_champion_when_origin_and_protected_layers_frozen(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        for pair in PAIRS:
            self.assertEqual(model(c,pair,0,0),c)
            out=model(c,pair,1,-1)
            for k in ("winning_offer","commit_finish","trade_premium","trade_defense","counteroffer"):
                self.assertEqual(out[k],c[k])
            self.assertNotEqual(out,c)

    def test_misaligned_boards_rejected(self):
        def make(pair):
            return {name(pair,x,y):[[10+i+int(x==1),1,4,0,24] for i in range(12)] for x,y in GRID}
        with self.assertRaises(AssertionError):surface({k:make("growth") for k in ("mixed","strict")},"growth")
