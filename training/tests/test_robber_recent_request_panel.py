from collections import Counter
import unittest

import validate_robber_recent_request as lab


class RobberPanelTest(unittest.TestCase):
    def test_disjoint_balanced_panel(self):
        seen=set()
        for i in range(lab.SHARDS):
            keys=lab.keys(i)
            self.assertFalse(seen.intersection(keys))
            seen.update(keys)
            self.assertEqual(set(Counter((m,p,o) for m,_,p,o in keys).values()),{7})
        for regime in lab.START:
            self.assertEqual(sum(z[0]==regime for z in seen),1008)

    def test_fresh_board_bands(self):
        ids={s for j in range(lab.SHARDS) for _,s,_,_ in lab.keys(j)}
        self.assertEqual(len(ids),504)
        self.assertFalse(ids.intersection(range(lab.probe.SEED,lab.probe.SEED+lab.probe.BOARDS)))
