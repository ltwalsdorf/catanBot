import unittest
import training
import train_substitute_counter_rank as t


class SubstituteCounterRankTest(unittest.TestCase):
    def test_trade_model_distinguishes_responses_from_confirmed_terms(self):
        a=dict(win=0,turn=50,quoted=False,reply="reject",any_trade=False,exact_trade=False,net=0,maker_builds=0)
        b=dict(a,quoted=True,reply="accept")
        c=dict(b,any_trade=True,exact_trade=True,net=1)
        q=t.metrics([dict(row={"job":[21,0,0,False]},menu={},outcomes=[[a,b,c],[a,b,c]])],{})
        self.assertEqual(q["false"]["neutral"]["reply:accept"],2)
        self.assertEqual(q["false"]["neutral"]["exact_trade"],0)
        self.assertEqual(q["false"]["premium"]["menus_exact_closed"],1)
        self.assertEqual(q["false"]["premium"]["net"],2)

    def test_pair_model_can_pass_over_both_counters(self):
        m={"x":[0.]*len(t.BASE)}
        n=2+2*len(t.BASE)
        self.assertEqual(t.select(m,dict(scale=[1.]*n,coeff=[0.]*n)),0)
        self.assertEqual(t.select(m,dict(scale=[1.]*n,coeff=[0.,.3]+[0.]*(n-2))),2)
