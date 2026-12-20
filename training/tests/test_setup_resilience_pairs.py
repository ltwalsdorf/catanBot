import unittest

import numpy as np
import train_setup_resilience_pairs as job


class SetupPairTest(unittest.TestCase):
    def test_style_tail_keys_match_but_boards_do_not_share(self):
        r=dict(seed=7,seat=1,strict=False,position=dict(step=11))
        self.assertEqual(job.keys(r,4),job.keys(dict(r,strict=True),4))
        self.assertFalse(set(job.keys(r,4))&set(job.keys(dict(r,seed=8),4)))

    def test_board_support_not_doubled_by_trading_tail(self):
        rows=[dict(seed=i,seat=i%4,order=i%6,strict=False,position=dict(actions=[0,1])) for i in range(job.QUOTA["fit"])]
        across=job.select(rows,"fit")
        self.assertEqual(len(across),len(rows)*2)
        self.assertEqual(len({q["seed"] for q in across}),len(rows))
        self.assertEqual(job.select(rows[:-1],"fit"),[])

    def test_learns_from_a_two_site_menu(self):
        x=np.zeros(13)
        y=x.copy()
        y[6]=1
        r=dict(position=dict(x=[x.tolist(),y.tolist()],outcomes=[[[0,10],[1,10]]]))
        full=job.fit([r],True)
        plain=job.fit([r],False)
        self.assertGreater(job.score(r,full,True)[0],.1)
        self.assertEqual(job.score(r,plain,False)[0],0)
