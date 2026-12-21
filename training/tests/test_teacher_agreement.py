import unittest

from simulator import Action
from train_teacher_agreement import agreement


class TeacherAgreementTests(unittest.TestCase):
    def setUp(self):
        self.anchor=Action("end")
        self.control=Action("buy")
        self.other=Action("road",(7,))
        self.neighbor=Action("road",(8,))
        self.legal={self.control,self.other,self.neighbor}

    def test_exact_action_majority(self):
        for moves in ((self.other,self.neighbor,self.other),(self.control,self.other,self.other)):
            self.assertEqual(agreement(moves,self.legal,self.anchor,self.control),self.other)

    def test_disagreement_cannot_pool_road_family(self):
        self.assertIsNone(agreement((self.control,self.other,self.neighbor),self.legal,self.anchor,self.control))

    def test_agreement_cannot_choose_excluded_anchor_control_or_illegal(self):
        for excluded in self.anchor,self.control,Action("buy",(1,)):
            self.assertIsNone(agreement((excluded,excluded,self.other),self.legal,self.anchor,self.control))
