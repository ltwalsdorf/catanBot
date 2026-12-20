from types import SimpleNamespace
import unittest

import train_first_point_access as job


class PointAccessTest(unittest.TestCase):
    def view(self,**kw):
        return SimpleNamespace(**dict(dict(seat=1,phase="main",offer=None,turn=24,
                                           actions=[SimpleNamespace(kind="city")]),**kw))

    def test_first_own_legal_point_kept(self):
        a=job.observe(self.view(),1,20,None)
        self.assertEqual(a,[4,["city"]])
        self.assertEqual(job.observe(self.view(turn=25,actions=[SimpleNamespace(kind="settlement")]),1,20,a),a)

    def test_other_player_pre_roll_or_late_cannot_label(self):
        for v in (self.view(seat=0),self.view(phase="roll"),self.view(turn=29),self.view(offer=True)):
            self.assertIsNone(job.observe(v,1,20,None))

    def test_immediately_legal_point_excluded_before_scoring(self):
        self.assertIsNone(job.capture(None,self.view(),None,1))


if __name__=="__main__":
    unittest.main()
