import copy
import unittest

from fit_loss_paths import run
from audit_loss_paths import SEED


class ProbeTest(unittest.TestCase):
    def test_held_board_outcomes_do_not_enter_fit_and_early_finishes_excluded(self):
        def source(i):
            return dict(seed=SEED+i,seat=0,winner=i%2,snapshots={"6":[i%6,2,i%4+2,3,1,1]},
                        first={"city":4} if i%2==0 else {})
        raw = {"ordinary":[source(i) for i in range(48)],
               "conservative":[source(i) for i in range(48)]}
        raw["ordinary"][31]["snapshots"]={}
        original=run(raw)
        changed=copy.deepcopy(raw)
        for r in changed["ordinary"][30:]+changed["conservative"]:
            r["winner"]=1-r["winner"]
        flipped=run(changed)
        self.assertEqual(original["models"],flipped["models"])
        self.assertEqual(original["training_games"],30)
        self.assertEqual(original["held"]["ordinary"]["excluded"],1)
        self.assertEqual(original["held"]["conservative"]["games"],18)
