import unittest
import training
import train_rescued_menu_rank as t


class RecoveredMenuTest(unittest.TestCase):
    def test_later_needs_failed_first_not_just_late(self):
        p=dict(ordinal=3,runner_up=False)
        self.assertIsNone(t.route(p,None))
        self.assertEqual(t.route(p,15),"later")

    def test_exclusive_label_precedence(self):
        self.assertEqual(t.route(dict(ordinal=1,runner_up=True),None),"runner")
        self.assertEqual(t.route(dict(ordinal=2,runner_up=True),4),"runner")
        self.assertEqual(t.route(dict(ordinal=1,runner_up=False),None),"first")

    def test_empty_gate_does_not_open_labels(self):
        _,z=t.schedule({"fit":[],"hold":[]})
        self.assertFalse(z)
