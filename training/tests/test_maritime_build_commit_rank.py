import unittest

import train_maritime_build_commit_rank as job


class MaritimeCommitTest(unittest.TestCase):
    def test_full_rotation_and_disjoint_boards(self):
        fit,held=map(job.jobs,("fit","hold"))
        self.assertFalse({f[0] for f in fit}&{r[0] for r in held})
        for rows in fit,held:
            self.assertEqual(len(rows),job.BOARDS*8)
            for start in range(0,len(rows),8):
                self.assertEqual({r[2:] for r in rows[start:start+8]},
                                 {(p,s) for p in range(4) for s in (False,True)})
            self.assertEqual({sum(r[1]==j for r in rows) for j in range(6)}, {len(rows)//6})

    def test_fitting_uses_ordered_matched_actions(self):
        data=[{"strict":s,"position":{"x":[1,2,3],"tapes":[0,1,2,3],"rollouts":[
            [[0,30],[0,30],[1,32,1,1]],[[0,40],[0,40],[1,43,1,1]],
            [[0,51],[0,51],[1,51,1,1]],[[1,40],[1,40],[1,40,0,1]]]}}
              for s in (False,True)]
        model=job.fit(data)
        for m in job.metrics(data,model).values():
            self.assertEqual((m["natural"],m["prefix"],m["commit"],m["ranker"]),(1,1,4,4))
            self.assertEqual((m["forced_tails"],m["completed_tails"]),(3,4))
        self.assertFalse(job.gate(job.metrics(data,model)))

    def test_real_package_and_exact_matched_replay(self):
        init,_=job.setup()
        job.core.core.init(*init)
        for keys in job.jobs("fit")[:64]:
            r=job.census(keys)
            if r["menus"]:
                break
        else:
            self.fail("Expected at least one legal package")
        record={**{k:r[k] for k in job.KEYS},"position":next(iter(r["menus"].values()))}
        a=job.label((record,1))
        self.assertEqual(job.label((record,1)),a)
        p=a["position"]
        self.assertEqual("bank",p["actions"][1][0])
        self.assertIn(p["actions"][2][0],job.BUILDS)
        self.assertTrue(all(arm[0] in (0,1) for arm in p["rollouts"][0]))
