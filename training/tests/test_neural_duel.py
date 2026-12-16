import json
from pathlib import Path
from unittest import TestCase
from planning_neural_duel import ARCH,FEATURES,WIDTH,configure,utility,allowed,feature_menu,policy
from run import Simulation

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"

def head():
    return {"w":[[0.]*len(FEATURES) for _ in range(WIDTH)],"b":[0.]*WIDTH,
            "u":[0.]*WIDTH,"floor":.08,"scope":"safe"}

class NeuralDuelTests(TestCase):
    def test_shape_and_antisymmetry(self):
        m=head();m["w"][0][0]=.5;m["u"][0]=1.
        p=configure(m)
        x=(1.,)*len(FEATURES);y=(0.,)*len(FEATURES)
        self.assertGreater(utility(p,x)-utility(p,y),0)
        self.assertAlmostEqual(utility(p,x)-utility(p,y),-(utility(p,y)-utility(p,x)))
        for bad in ({**m,"w":m["w"][:-1]},{**m,"b":[float("nan")]*WIDTH},{**m,"u":[True]*WIDTH}):
            with self.assertRaises(ValueError):configure(bad)

    def test_native_inference_matches_numpy_and_fit_moves_utility(self):
        import numpy as np
        from fit_neural_duel import train
        x=np.zeros((18,len(FEATURES)))
        z=x.copy();z[:,0]=1
        m=train(x,z,np.full(18,.86),np.ones(18),34,.001)
        m.update(floor=.08,scope="safe")
        q=configure(m)
        self.assertGreater(utility(q,z[0])-utility(q,x[0]),.2)
        exact=np.tanh(z@np.asarray(m["w"]).T+np.asarray(m["b"]))@np.asarray(m["u"])
        self.assertAlmostEqual(float(exact[0]),utility(q,z[0]),places=9)

    def test_feature_menu_contains_only_legal_alternatives(self):
        a=json.loads(MODEL.read_text())
        cand={**a,"architecture":ARCH,"neural_duel":head()}
        seed=18
        g=Simulation(seed,[policy(seed*4+i,i,cand) for i in range(4)],resource_observers=True)
        found=False
        for _ in range(1200):
            if g.game.winner is not None:break
            bot,v=g.decision()
            lock=bool(bot.cert_queue)
            step=bot.choose(v)
            if allowed(bot,v,step,lock):
                t=feature_menu(bot,v,step)
                if t:
                    x,rows=t
                    self.assertEqual(len(x),len(FEATURES))
                    for k,y,gap in rows:
                        self.assertNotEqual(k,step)
                        self.assertIn(k,v.actions)
                        self.assertEqual(len(y),len(FEATURES))
                    found=True;break
            g.advance(step)
        self.assertTrue(found)
