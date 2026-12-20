from types import SimpleNamespace
import unittest

import train_road_wait_conversion as job


class RoadWaitTest(unittest.TestCase):
    def test_structural_point_does_not_credit_awards(self):
        g=SimpleNamespace(buildings=[(0,2),None,(1,1),(0,1)],road_award=1)
        self.assertEqual(job.structural(g,0),3)
        self.assertEqual(job.structural(g,1),1)

    def test_mechanism_censors_both_arms_when_one_ends_before_observation(self):
        r=dict(strict=False,position=dict(x=[1.],extended=[1.,.25],
              rollouts=[[[0,70,0],[1,72,1]],[[1,65,None],[0,74,1]]]))
        m=job.metrics([r],job.fit_heads([r]))["0"]
        self.assertEqual(m["pairs"],2)
        self.assertEqual(m["structural_pairs"],1)
        self.assertEqual(m["anchor_built"],0)
        self.assertEqual(m["always_built"],1)
