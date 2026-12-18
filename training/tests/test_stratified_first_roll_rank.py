import unittest
from itertools import islice
import training
import train_stratified_first_roll_rank as t


class StratifiedFirstRollTest(unittest.TestCase):
    def test_forcing_first_preserves_entire_iid_suffix(self):
        a=list(islice(t.tape(5),20))
        for first in t.TOTALS:
            b=list(islice(t.tape(5,first),20))
            self.assertEqual(b,[first,*a[1:]])

    def test_roll_probabilities_are_exact_ordered_dice_count(self):
        self.assertEqual(t.WEIGHTS,tuple(sum(a+b==r for a in range(1,7) for b in range(1,7)) for r in t.TOTALS))

    def test_stratified_target_uses_physical_not_uniform_weights(self):
        rows=[[[0,20,2],[int(k==7),20,2]] for k in t.TOTALS]
        p={"outcomes":{"iid":rows,"stratified":rows}}
        self.assertAlmostEqual(t.target(p,"iid"),1/11)
        self.assertAlmostEqual(t.target(p,"stratified"),1/6)
