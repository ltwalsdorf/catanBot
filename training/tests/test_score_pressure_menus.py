import unittest
from types import SimpleNamespace

from census_score_pressure_menus import candidates, phase, prevalence, urgent_loss


class ScorePressureMenusTests(unittest.TestCase):
    def test_visible_rival_score_and_own_score_define_pressure(self):
        v=SimpleNamespace(scores=(6,4,8,3),seat=0,phase="main",offer=None)
        self.assertEqual(phase(v),"eight_plus/behind")
        v.scores=(7,4,8,3)
        self.assertEqual(phase(v),"eight_plus/close")
        v.offer=object()
        self.assertIsNone(phase(v))

    def test_retroactive_urgency_never_counts_wins_or_later_losses(self):
        r=dict(winner=1,seat=0,end_turn=24)
        self.assertTrue(urgent_loss(r,{"turn":20}))
        self.assertFalse(urgent_loss(r,{"turn":19}))
        self.assertFalse(urgent_loss({**r,"winner":0},{"turn":20}))

    def test_nomination_needs_distinct_boards_in_both_markets(self):
        k="eight_plus/behind/road>end"
        rows=[dict(seed=i,winner=1,seat=0,end_turn=24,strict=s,first={},
                   menus={k:{"turn":20}}) for i in range(12) for s in (False,True)]
        self.assertEqual(candidates(prevalence(rows)),[k])
        self.assertEqual(candidates(prevalence(rows[:-1]+[rows[1]])),[])
