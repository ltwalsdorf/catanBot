import unittest

import numpy as np

from train_second_menu_rank import QUOTA, TARGETS, fit, select


class SecondMenuRankTests(unittest.TestCase):
    def test_plan_balances_prefix_arms_and_does_not_reuse_boards(self):
        c=[]
        for strict in (False,True):
            for i in range(8*QUOTA):
                d=TARGETS[i % 2]
                p={"direction":d}
                n={"status":"menu","position":p}
                c.append(dict(seed=i,seat=i%4,strict=strict,position=p,next=[n,n]))
        plan=select(c)
        self.assertEqual(len(plan),8*QUOTA)
        for s in (False,True):
            q=[x for x in plan if x["strict"]==s]
            self.assertEqual(len(set(x["seed"] for x in q)),len(q))
            for d in TARGETS:
                for a in (0,1):
                    self.assertEqual(sum(x["arm"]==a and x["position"]["direction"]==d
                                         for x in q),QUOTA)
        self.assertEqual(select([x for x in c if not x["strict"]]),[])

    def test_pooled_weights_balance_equal_opposite_labels(self):
        data=[dict(arm=a,second=dict(x=[1,2]),
                   outcomes=[[(int(a==1),2),(int(a==0),2)]]) for a in (0,1)]
        w=fit(data)["heads"]
        np.testing.assert_allclose(w["pooled"],[0,0])
        np.testing.assert_allclose(w["natural_only"],-np.array(w["swapped_only"]))
