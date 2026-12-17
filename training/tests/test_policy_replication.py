from unittest import TestCase

import training
from train_policy_replication import audit, fit


def example(seed,seat,strict,x,early,late):
    return dict(seed=seed,seat=seat,strict=strict,x=[x],wins=[early]*3+[late]*3)


class PolicyReplicationTests(TestCase):
    def test_hindsight_probe_only_selects_using_first_tapes(self):
        model=fit([example(i,0,s,i%2,[1,0],[1,0])
                   for i in range(6) for s in (False,True)])
        rows=[example(10,i,s,0,[0,1],[1,0]) for i in range(4) for s in (False,True)]
        data=audit(rows,model)
        for r in data.values():
            self.assertEqual(r["first_half_switch_boards"],1)
            self.assertEqual(r["first_half_net_wins_on_selected"],12)
            self.assertEqual(r["second_half_net_wins_on_first_half_selected"],-12)
            self.assertEqual(r["same_sign_nonzero_boards"],0)
            self.assertEqual([a["vs_incumbent"] for a in r["frozen_model_halves"]],[0,0])
