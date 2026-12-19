import unittest

from train_ranker_trust_policy import alternative,select


class RankerTrustTests(unittest.TestCase):
    def test_same_gate_control_uses_incumbent_next_move(self):
        p=dict(actions=[dict(x=[0]),dict(x=[.01]),dict(x=[.03])])
        m=dict(scale=[1],weights=[1])
        self.assertEqual(alternative(p,"early",6,m),0)
        self.assertEqual(alternative(p,"late",6,m),2)
        self.assertEqual(alternative(p,"late",6,m,True),1)
        self.assertEqual(alternative(p,"late",6,dict(scale=[1],weights=[0])),0)

    def test_strict_penalty_and_exposure_gate(self):
        def row(a,b,n):
            return {str(i):dict(pairs=dict(ranker=dict(gain=v)),stats=dict(ranker=dict(edited_games=n)))
                    for i,v in enumerate((a,b))}
        m,_=select(dict(early=row(.13,-.03,12),late=row(.02,.02,10),all=row(.1,.1,2)))
        self.assertEqual(m,"late")
