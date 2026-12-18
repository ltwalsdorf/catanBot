import unittest

import numpy as np
import training
import train_joint_paid_menus as t


def census(base, offset=0):
    return [dict(seed=base+i,order=i%6,seat=i%4,strict=s,
                 menus={a+">"+k:dict(step=20+(offset if j==2 else 0),turn=25,
                                     actions=[[a,[1]],[k,[2]]],x=[.2]*23)
                        for a,*others in t.TRIPLES for j,k in enumerate(others,1)})
            for i in range(40) for s in (False,True)]


class JointPaidMenusTest(unittest.TestCase):
    def test_triads_require_same_context_and_cover_both_regimes(self):
        counts,p=t.schedule(dict(fit=census(100),hold=census(200)))
        self.assertEqual([len(p[k]) for k in ("fit","hold")],[64,48])
        self.assertTrue(all(n==40 for group in counts.values() for n in group.values()))
        self.assertEqual(t.schedule(dict(fit=census(100),hold=census(200,1)))[1],{})

    def test_shared_action_scores_are_transitive_and_applied_with_margin(self):
        rows=[dict(position=dict(x=[[i/20]*23,[(16-i)/20]*23],
              outcomes=[[[0,30],[i%2,30],[1,31]]]*4)) for i in range(16)]
        model=t.fit(rows)
        z=t.inputs(rows[3]["position"])/model["scale"]
        a,b=z@model["joint"]
        self.assertAlmostEqual(a+(z[1]-z[0])@model["joint"],b)
        self.assertEqual(t.choose([.02,.01]),0)
        self.assertEqual(t.choose([.05,.08]),2)
