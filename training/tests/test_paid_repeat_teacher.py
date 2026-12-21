import unittest
from unittest.mock import patch

from train_paid_repeat_teacher import fit_heads,gate


class PaidRepeatTeacherTests(unittest.TestCase):
    def test_teacher_averages_treatment_contrasts_without_changing_inputs(self):
        row={"position":{"x":[7.],"rollouts":[[[0,20,0],[1,21,0],[1,22,1],[0,23,1]]]}}
        with patch("train_paid_repeat_teacher.fit",side_effect=lambda x:x):
            heads=fit_heads([row])
        self.assertEqual(heads["natural_labels"],[{"position":{"x":[7.],"rollouts":[[[0,20],[1,21]]]}}])
        self.assertEqual(heads["repeat_teacher"],[{"position":{"x":[7.],"rollouts":[[[.5,20],[.5,21]]]}}])

    def test_gate_requires_more_than_choosing_the_same_menus(self):
        self.assertFalse(gate({"0":{"different":0}}))
        self.assertFalse(gate({"0":{"different":2,"wins":{"0":{
            "repeat_teacher":[2,3],"natural":[1,4],"always":[1,2]}}}}))
