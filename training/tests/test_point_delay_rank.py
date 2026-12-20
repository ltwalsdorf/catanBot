import unittest

import train_point_delay_rank as job


class PointDelayTest(unittest.TestCase):
    def test_board_used_only_once_per_style(self):
        total=2*job.QUOTA["fit"]
        rows=[dict(seed=i,seat=i%4,order=i%6,strict=s,menus={
            k+"/natural":dict(actions=[[k,[]],["road",[]],["end",[]]],standing=4+i%4)
            for k in job.point.KINDS})
            for i in range(total) for s in (False,True)]
        got=job.schedule(rows,"fit")
        self.assertEqual(len(got),2*total)
        self.assertEqual(len({(r["seed"],r["strict"]) for r in got}),2*total)
        self.assertEqual(job.schedule(rows[:-1],"fit"),[])

    def test_matched_budget_deterministic_at_ties(self):
        self.assertEqual(job.ranking([[1,2],[2,0],[.2,.3]],1),{0})
        self.assertEqual(job.ranking([[1,2],[2,0],[.2,.3]],2),{0,1})


if __name__=="__main__":
    unittest.main()
