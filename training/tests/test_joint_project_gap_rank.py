from types import SimpleNamespace
from unittest import TestCase

from simulator import Action, COSTS
from train_joint_project_gap_rank import gaps


class JointFundingTest(TestCase):
    def test_distinct_projects_cannot_each_spend_same_cards(self):
        stock = tuple(max(a, b) for a, b in zip(COSTS["city"], COSTS["buy"], strict=True))
        overlap = sum(min(a, b) for a,b in zip(COSTS["city"], COSTS["buy"], strict=True))
        v = SimpleNamespace(seat=0, development_remaining=2)
        state = SimpleNamespace(buildings=((0,1),), roads=(), hand=stock)
        self.assertGreater(overlap, 0)
        self.assertEqual(gaps(v,state,Action("end")), ([10,overlap,10],[0,1,0]))

    def test_development_purchase_consumes_last_card(self):
        v = SimpleNamespace(seat=0, development_remaining=1)
        stock = tuple(a+b for a,b in zip(COSTS["city"], COSTS["buy"], strict=True))
        state = SimpleNamespace(buildings=((0,1),), roads=(), hand=stock)
        self.assertEqual(gaps(v,state,Action("end")), ([10,0,10],[0,1,0]))
        self.assertEqual(gaps(v,state,Action("buy")), ([10,10,10],[0,0,0]))
