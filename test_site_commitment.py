from unittest import TestCase
from types import SimpleNamespace as N
from unittest.mock import patch
from planning_site_commitment import WIDTH,options,predict,configure
from simulator import Action

class SiteCommitmentTest(TestCase):
    def test_does_not_apply_without_contest_or_with_proof(self):
        b=N(last_certificate=False,last_winning_quote=False)
        v=N(phase="main",offer=None,scores=[3,3,3,3],seat=0,actions=[Action("end")])
        self.assertEqual(options(b,v,Action("end"),False),[])
        self.assertEqual(options(b,v,Action("end"),True),[])
    def test_same_site_features_only_from_public_state(self):
        b=N(last_certificate=False,last_winning_quote=False,score=lambda v,a,l=None:1.)
        board=N(numbers=(0,)*19,ports=())
        v=N(phase="main",offer=None,scores=[3,3,3,3],seat=0,actions=[Action("end"),Action("settlement",(0,))],
            buildings=[None]*54,board=board,hand=(1,1,1,1,0),turn=8)
        with patch("planning_site_commitment.accessible_rivals",return_value={1:[0]}),patch(
            "planning_site_commitment.claim_probability",return_value=.4):
            a,r,x=options(b,v,Action("end"),False)[0]
            self.assertEqual((a,r,len(x)),(Action("settlement",(0,)),1,WIDTH))
            self.assertEqual(x[2],.4)
            self.assertGreater(predict([0]*WIDTH,"heuristic",x),0)
    def test_validation(self):
        w=[0.]*WIDTH
        self.assertEqual(configure(dict(weights=w,margin=.04,mode="fitted"))[1],.04)
        with self.assertRaises(ValueError):configure(dict(weights=w,margin=.04,mode="unknown"))
