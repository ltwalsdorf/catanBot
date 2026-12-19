from types import SimpleNamespace
from unittest import TestCase
from train_temporary_pressure_router import review, wants, warranted


class TemporaryPressureTest(TestCase):
    def test_review_only_once_per_own_roll_turn(self):
        v=SimpleNamespace(seat=2,phase="roll",offer=None,turn=22)
        self.assertTrue(review(v,2,18))
        self.assertFalse(review(v,2,22))
        self.assertFalse(review(v,1,18))
        v.phase="robber"
        self.assertFalse(review(v,2,18))

    def test_temporary_schedule_has_shared_limit(self):
        self.assertEqual([i for i in range(8) if wants(1,i,i,False)],[0,1,2,3])
        pressure=[False,True,True,False,True,True,False,True,True]
        used=[]
        for i,p in enumerate(pressure):
            if wants(2,i,len(used),p):
                used.append(i)
        self.assertEqual(used,[1,2,4,5])
        self.assertFalse(wants(2,8,0,True))
        self.assertFalse(wants(0,1,0,True))

    def test_pressure_uses_both_position_and_economy(self):
        self.assertTrue(warranted(1,0,0))
        self.assertTrue(warranted(1,-.1,2))
        self.assertFalse(warranted(1,-.1,1))
        self.assertFalse(warranted(0,1,9))
