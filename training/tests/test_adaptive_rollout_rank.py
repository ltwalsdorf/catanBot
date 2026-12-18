import unittest
import training
import train_adaptive_rollout_rank as t


class AdaptiveRolloutRankTest(unittest.TestCase):
    def menu(self,delta,direction="bank>end",strict=False):
        return {"direction":direction,"strict":strict,
                "position":{"outcomes":[[[int(x<0),10],[int(x>0),10]] for x in delta]}}

    def test_high_variance_gets_more_and_cell_budget_is_preserved(self):
        rows=[self.menu([-1,1,-1,1]),self.menu([0]*4),
              self.menu([0]*4,strict=True),self.menu([0]*4,"buy>end")]
        n=t.allocation(rows)
        self.assertGreater(n[0],n[1])
        self.assertEqual(sum(n[:2]),2*t.FLAT)
        self.assertEqual(n[2:],[t.FLAT,t.FLAT])
        self.assertTrue(all(t.MIN<=q<=t.MAX for q in n))

    def test_budget_is_sign_invariant(self):
        a=self.menu([-1,1,1,0])
        b=self.menu([1,-1,-1,0])
        c=self.menu([0]*4)
        self.assertEqual(t.allocation([a,c]),t.allocation([b,c]))

    def test_target_uses_allocated_prefix_only(self):
        p=self.menu([0,0,1,1])["position"]
        self.assertEqual(t.target(p,2),0.)
        self.assertEqual(t.target(p),.5)
