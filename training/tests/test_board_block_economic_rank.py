import unittest
import train_board_block_economic_rank as job


class BoardBlockTest(unittest.TestCase):
    def test_board_grouping(self):
        self.assertEqual(job.block({"seed":4,"seat":0}),job.block({"seed":4,"seat":3,"strict":True}))
        self.assertEqual({job.block({"seed":s}) for s in range(60)},set(range(job.FOLDS)))

    def test_fresh_jobs_balanced(self):
        keys=job.jobs()
        self.assertEqual(len(set(keys)),480)
        for _,order,_,_ in keys:
            self.assertLess(order,6)
        from collections import Counter
        self.assertEqual(set(Counter((o,s,b) for _,o,s,b in keys).values()),{10})

    def test_archive_is_fit_only_and_disjoint(self):
        rows=job.load()
        self.assertEqual(len(rows),176)
        self.assertFalse({r["seed"] for r in rows}&{z[0] for z in job.jobs()})
