from types import SimpleNamespace
import unittest

from board import EDGES,POINTS
from planning_certified_finish import State
from simulator import Action
from train_exact_followup_options import followups


class FollowupOptionsTest(unittest.TestCase):
    def test_ending_does_not_leave_a_current_turn_followup(self):
        self.assertEqual(followups(None,None,Action("end")),(0.,)*10)

    def test_last_development_card_cannot_be_bought_twice(self):
        b=(None,)*len(POINTS)
        r=(None,)*len(EDGES)
        h=(0,0,2,2,2)
        g=State(b,r,h,(19,19,17,17,17),2,None)
        v=SimpleNamespace(seat=0,board=SimpleNamespace(ports=()),development_remaining=1)
        self.assertEqual(followups(v,g,Action("buy"))[5],0)
        v.development_remaining=2
        self.assertEqual(followups(v,g,Action("buy"))[5],.2)

    def test_spending_a_recipe_changes_the_exact_next_menu(self):
        b=((0,1),)+(None,)*(len(POINTS)-1)
        g=State(b,(None,)*len(EDGES),(0,0,1,2,3),(19,19,18,17,16),2,None)
        v=SimpleNamespace(seat=0,board=SimpleNamespace(ports=()),development_remaining=3)
        self.assertEqual(followups(v,g,Action("city",(0,)))[5],0)
        self.assertEqual(followups(v,g,Action("buy"))[1],0)
