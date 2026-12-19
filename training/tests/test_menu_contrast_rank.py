import unittest

from train_menu_contrast_rank import contrast,pairs,pick,train


class MenuContrastTests(unittest.TestCase):
    def test_contrasts_are_antisymmetric_and_two_fits_use_same_features(self):
        p=dict(actions=[dict(x=[0]),dict(x=[1]),dict(x=[2])],
               rollouts=[[[0,1],[0,1],[1,1]],[[0,1],[0,1],[1,1]]])
        self.assertEqual(len(pairs(p,"multi")),3)
        self.assertEqual(pairs(p,"single"),[(0,1)])
        self.assertEqual(contrast(p,0,1).tolist(),(-contrast(p,1,0)).tolist())
        rows=[dict(strict=b,position=p) for b in (False,True)]
        models=train(rows)
        self.assertEqual(pick(p,models["single"]),0)
        self.assertEqual(pick(p,models["multi"]),2)
