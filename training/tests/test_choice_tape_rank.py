import unittest

import numpy as np
import train_choice_tape_rank as job


def row(strict, seed=7, favored=1):
    vectors=np.zeros((2,23))
    vectors[0,7]=2
    vectors[1,8]=2
    return dict(seed=seed,seat=0,order=1,strict=strict,position=dict(
        actions=[["city",[]],["buy",[]],["end",[]]],x=vectors.tolist(),outcomes=[
            [[int(i==favored),30] for i in range(3)] for _ in range(4)]))


class ChoiceFitTest(unittest.TestCase):
    def test_concordant_wins_are_not_directional_preferences(self):
        q=row(False)
        q["position"]["outcomes"]=[[[1,31],[1,32],[1,33]]]
        _,w,l=job.contrasts([q])
        self.assertTrue(np.all(w==0))
        self.assertTrue(np.all(l==0))
        model=job.fit([q])
        self.assertTrue(np.all(np.asarray(model["logistic"])==0))

    def test_both_heads_choose_supported_alternative(self):
        rows=[row(False),row(True)]
        model=job.fit(rows)
        for c in job.metrics(rows,model).values():
            self.assertEqual(c["logistic"],4)
            self.assertEqual(c["ridge"],4)
            self.assertEqual(c["matched"],4)
            self.assertEqual(c["anchor"],0)
            self.assertEqual(c["different"],0)

    def test_support_requires_distinct_boards_within_style(self):
        rows=[row(s,i) for s in (False,True) for i in range(job.QUOTA["fit"])]
        self.assertEqual(len(job.select(rows,"fit")),2*job.QUOTA["fit"])
        self.assertEqual(job.select(rows+rows[:-1],"fit"),job.select(rows,"fit"))
        self.assertEqual(job.select(rows[:-1],"fit"),[])


if __name__=="__main__":
    unittest.main()
