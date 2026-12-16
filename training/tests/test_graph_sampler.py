from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import numpy as np
from stage_graph_sampler import patched


class GraphSamplerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=Path(__file__).resolve().parents[2]/"docs/runtime/browser_tensor.py"
        old,new={},{}
        raw=f.read_bytes()
        exec(compile(raw,str(f),"exec"),old)
        exec(compile(patched(raw),str(f),"exec"),new)
        cls.old=staticmethod(old["multinomial"])
        cls.draw=staticmethod(new["multinomial"])

    def test_near_one_rounding_does_not_select_padding(self):
        class NearOne(random.Random):
            def random(self):return 1-2**-53
        g=SimpleNamespace(random=NearOne())
        w=np.array([.4,.6,0.],dtype=np.float32)
        self.assertEqual(self.old(w,1,generator=g).item(),2)
        self.assertEqual(self.draw(w,1,generator=g).item(),1)
        self.assertEqual(self.draw(np.array([0.,1.,0.],dtype=np.float32),1,generator=g).item(),1)

    def test_each_draw_advances_rng_once(self):
        a,b=random.Random(123),random.Random(123)
        for _ in range(100):
            s=self.draw(np.array([.4,0,.6,0],dtype=np.float32),1,generator=SimpleNamespace(random=a)).item()
            b.random()
            self.assertIn(s,(0,2))
            self.assertEqual(a.getstate(),b.getstate())

    def test_invalid_inputs_fail_without_rng_change(self):
        r=random.Random(3);snap=r.getstate();g=SimpleNamespace(random=r)
        for v in ([],[0,0],[1,-.01],[1,np.nan],[1,np.inf]):
            with self.assertRaises(ValueError):
                self.draw(np.array(v,dtype=np.float32),1,generator=g)
            self.assertEqual(r.getstate(),snap)
