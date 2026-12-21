from types import SimpleNamespace
import unittest

from board import TILES
from simulator import Action
import train_postroll_knight_scarcity as job


class PostrollKnightScarcityTest(unittest.TestCase):
    def test_production_weights_city_twice_and_separates_resources(self):
        number=[0]*len(TILES)
        number[0]=6
        resources=[1]*len(TILES)
        buildings=[None]*(1+max(max(t) for t in TILES))
        q,r=TILES[0][:2]
        buildings[q]=(0,2)
        buildings[r]=(1,1)
        v=SimpleNamespace(board=SimpleNamespace(numbers=number,resources=resources),
                          buildings=buildings)
        rows,totals=job.production(v)
        self.assertEqual(rows[0],[10,5,0,0])
        self.assertEqual(totals,[[0,10,0,0,0],[0,5,0,0,0],[0]*5,[0]*5])

    def test_roll_and_immediate_army_award_are_not_overridden(self):
        v=SimpleNamespace(seat=0,actions=[Action("roll"),job.KNIGHT],scores=(7,6,4,5),
                          robber=4,knights_played=(2,1,1,0),army_award=None)
        self.assertIsNone(job.capture(None,v,job.KNIGHT,0))
        v.actions=[job.END,job.KNIGHT]
        self.assertIsNone(job.capture(None,v,job.END,0))

    def test_horizon_omits_both_arms_if_one_is_censored(self):
        r=dict(strict=False,position=dict(x=[1.],extended=[1.,.25],
              rollouts=[[[0,70,0],[1,72,1]],[[1,65,None],[0,74,1]]]))
        m=job.metrics([r],job.fit_heads([r]))["0"]
        self.assertEqual((m["pairs"],m["structural_pairs"],m["anchor_built"],m["always_built"]),(2,1,0,1))
        self.assertEqual(m["scarcity_edits"],m["matched_edits"])
