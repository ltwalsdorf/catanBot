import unittest
from simulator import Action
import train_cross_architecture_proposals as j


class CrossProposalTest(unittest.TestCase):
    def test_alternative_is_distinct_legal_cross_family_and_within_band(self):
        a=Action("road",(0,))
        r=Action("road",(1,))
        top=Action("buy")
        b=Action("bank",(0,1))
        legal=[a,r,top,b]
        values={a:14,r:12,top:10,b:4}
        self.assertTrue(j.accept(b,a,top,legal,values))
        for rejected in (r,a,top,Action("city",(3,))):
            self.assertFalse(j.accept(rejected,a,top,legal,values))
        values[b]-=.001
        self.assertFalse(j.accept(b,a,top,legal,values))

    def test_gate_requires_edits_and_outperforming_fixed_proposals(self):
        r=dict(different=4,donor_edits=4,donor=72,score=69,fixed_anchor=70,
               fixed_donor=69,fixed_score=70,donor_first=1,donor_second=1)
        self.assertTrue(j.clears({"0":r,"1":r}))
        self.assertFalse(j.clears({"0":r,"1":{**r,"fixed_donor":73}}))
        self.assertFalse(j.clears({"0":r,"1":{**r,"donor_edits":3}}))
