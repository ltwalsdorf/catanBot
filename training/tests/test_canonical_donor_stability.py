import unittest

import train_canonical_donor_stability as job


def row(n,strict,x,y,w=1):
    return dict(source=n,strict=strict,weight=w,position=dict(
        x=[x],rollouts=[[[int(y<0),1],[int(y>0),1]]]))


class CanonicalDonorTest(unittest.TestCase):
    def test_duplicate_contrast_with_split_weight_is_invariant(self):
        base=[row(1,False,1,1),row(1,False,-1,-1),row(2,True,0,1)]
        split=[row(1,False,1,1,.5),row(1,False,1,1,.5),*base[1:]]
        a=job.balanced(base)
        b=job.balanced(split)
        for x,y in zip(a["weights"],b["weights"],strict=True):
            self.assertAlmostEqual(x,y)

    def test_source_size_does_not_overpower_other_source(self):
        a=row(1,False,0,1)
        b=row(2,False,0,-1)
        h=job.balanced([a]*12+[b])
        self.assertAlmostEqual(h["weights"][0],0.)

    def test_gate_requires_differences_from_equal_budget(self):
        row=dict(stable_edits=10,different=0,stable=100,anchor=10,always=20,
                 base=10,pool=20,matched=20,stable_first=1,stable_second=1)
        self.assertFalse(job.gate({"0":row,"1":row}))
