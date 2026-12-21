import unittest

from train_paid_group_pool import design, fit_heads, GROUPS, QUOTA, select


def menu(group, x=None, tapes=None):
    a,b=group.split("/")
    return dict(actions=[[a,[]],[b,[]]],x=x or [1.],rollouts=tapes or [[[0,7],[1,7]]])


class PaidGroupPoolTests(unittest.TestCase):
    def test_subgroup_blocks_only_one_group(self):
        self.assertEqual(design(menu("bank/road"),[0.],[1.],"shared").tolist(),[1.,1.])
        self.assertEqual(design(menu("bank/road"),[0.],[1.],"partial").tolist(),
                         [1.,1.,0.,1.,0.,0.,1.,0.])

    def test_select_balances_and_uses_each_board_once_per_market(self):
        rows=[dict(seed=i,seat=i%4,order=i%6,strict=s,menus={g:menu(g) for g in GROUPS})
              for i in range(len(GROUPS)*QUOTA["hold"]+5) for s in (False,True)]
        out=select(rows,"hold")
        self.assertEqual(len(out),len(GROUPS)*QUOTA["hold"]*2)
        for s in (False,True):
            a=[r for r in out if r["strict"]==s]
            self.assertEqual(len({r["seed"] for r in a}),len(a))
            for g in GROUPS:
                self.assertEqual(sum(r["bucket"]==g for r in a),QUOTA["hold"])

    def test_ridge_remains_finite_for_singular_constant_features(self):
        model=fit_heads([{"position":menu(g)} for g in GROUPS])
        self.assertTrue(all(abs(w)<100 for v in model["heads"].values() for w in v))
