from unittest import TestCase
from simulator import Action
from train_endpoint_shortlist import SCALES,distance,shortlist,select


class TestEndpointShortlist(TestCase):
    def candidate(self,score,idx,axis,delta):
        z=[0.]*len(SCALES)
        z[axis]=delta
        return score,Action("road",(idx,)),z

    def test_same_budget_diversity_and_score_are_different(self):
        a=self.candidate(10,1,0,0)
        b=self.candidate(9,2,1,.25)
        c=self.candidate(7,3,2,4)
        self.assertEqual(shortlist([c,b,a]),(a,b,c))
        self.assertEqual(distance(a[2],b[2]),1)
        self.assertEqual(distance(a[2],c[2]),2)

    def test_low_score_or_duplicate_endpoint_cannot_enter(self):
        a=self.candidate(10,1,0,0)
        b=self.candidate(9,2,1,.25)
        c=self.candidate(4,3,2,4)
        self.assertIsNone(shortlist([a,b,c]))
        c=self.candidate(9,3,1,.25)
        self.assertIsNone(shortlist([a,b,c]))

    def test_census_requires_independent_board_support(self):
        data=[dict(seed=0,order=0,seat=i%4,strict=bool(i%2),menus={"exchange":{},"build":{}})
              for i in range(24)]
        self.assertEqual(select(data,"hold"),[])
