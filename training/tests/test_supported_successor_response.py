import unittest
import training
import train_supported_successor_response as t


class SupportedSuccessorTest(unittest.TestCase):
    def test_unsupported_probes_excluded_even_if_numerous(self):
        rows=[dict(seed=i,seat=i%4,order=i%6,strict=s,kinds=k,prefix_probe=[i%2==0,False,False])
              for i in range(80) for s in (False,True) for k in t.t.joint.TRIPLES]
        result=t.schedule(dict(fit=rows,hold=rows))
        self.assertEqual([len(result[k]) for k in ("fit","hold")],[32,24])
        self.assertTrue(all(r["seed"]%2==0 for x in result.values() for r in x))
        self.assertEqual(t.schedule(dict(fit=rows,hold=rows[:10])),{})
