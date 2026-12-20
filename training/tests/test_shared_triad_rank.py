import unittest

import numpy as np
import train_shared_triad_rank as job


def sample(s):
    return dict(strict=s,position=dict(x=np.zeros((2,23)).tolist(),outcomes=[[[0,1],[1,1],[0,1]]]))


class SharedRankTest(unittest.TestCase):
    def test_weight_equal_by_domain_and_style(self):
        bank={444:[sample(False)]*2+[sample(True)],
              446:[sample(False)]+[sample(True)]*6,
              447:[sample(False)]*5+[sample(True)]}
        _,_,w,s=job.system(bank,job.WEIGHT)
        self.assertAlmostEqual(float(sum(w[s==1])),.5)
        self.assertAlmostEqual(float(sum(w[s==-1])),.5)
        self.assertAlmostEqual(float(sum(w[:6])),.125)

    def test_held_board_used_once_per_style(self):
        rows=[dict(seed=i,order=i%6,seat=i%4,strict=s,menus={
            "point":dict(actions=[["city",[]],["road",[]],["end",[]]]),
            "economy":dict(actions=[["bank",[]],["buy",[]],["end",[]]])})
            for i in range(job.QUOTA*2) for s in (False,True)]
        labels=job.select(rows)
        self.assertEqual(len(labels),4*job.QUOTA)
        self.assertEqual(len({(r["seed"],r["strict"]) for r in labels}),len(labels))
        self.assertEqual(job.select(rows[:-1]),[])


if __name__=="__main__":
    unittest.main()
