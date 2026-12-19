import unittest

from train_balanced_bank_wait import canonical,schedule,vector


class BalancedBankWaitTests(unittest.TestCase):
    def test_terminal_label_always_oriented_wait_then_bank(self):
        self.assertEqual(canonical({"anchor_wait":1},["wait","bank"]),["wait","bank"])
        self.assertEqual(canonical({"anchor_wait":0},["bank","wait"]),["wait","bank"])
        base=dict(x=[1,2,3,4],threat=[[1],[2],[3]])
        self.assertEqual(vector({**base,"anchor_wait":1},"common"),
                         vector({**base,"anchor_wait":0},"common"))
        self.assertNotEqual(vector({**base,"anchor_wait":1},"direction"),
                            vector({**base,"anchor_wait":0},"direction"))

    def test_quota_matches_both_directions_in_each_cell(self):
        rows=[]
        for strict in (False,True):
            for i in range(12):
                menus=[dict(standing=b,anchor_wait=w) for b in (0,1) for w in (0,1)
                       if i<7 or not w]
                rows.append(dict(seed=i,order=i%6,seat=i%4,strict=strict,menus=menus))
        _,fit=schedule(rows,"fit")
        self.assertFalse(fit)
        _,hold=schedule(rows,"hold")
        self.assertEqual(len(hold),7*8)
        self.assertEqual(sum(r["position"]["anchor_wait"] for r in hold),len(hold)//2)
