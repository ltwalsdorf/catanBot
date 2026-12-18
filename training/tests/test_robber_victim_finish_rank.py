from types import SimpleNamespace
import unittest
from unittest.mock import patch

import training
import train_robber_victim_finish_rank as t


class RobberVictimFinishRankTest(unittest.TestCase):
    def test_recipe_loss_and_gain_use_card_frequency(self):
        v=SimpleNamespace(seat=0,hand=(0,0,0,2,2),hand_sizes=(4,5,0,0))
        with patch.object(t,"feasible",return_value={"city":5}):
            x=t.estimate(v,1,{(0,0,0,2,3):1.})
        self.assertAlmostEqual(x[0],1.)
        self.assertAlmostEqual(x[4],.60)
        self.assertAlmostEqual(x[-1],1.)

    def test_insufficient_size_consistent_belief_mass_is_excluded(self):
        v=SimpleNamespace(seat=0,hand_sizes=(4,5,0,0))
        self.assertIsNone(t.estimate(v,1,{(1,0,0,0,0):.9,(0,0,0,2,3):.1}))

    def test_only_same_tile_alternate_can_enter_menu(self):
        a=t.Action("robber",(2,1))
        b=t.Action("robber",(2,2))
        c=t.Action("robber",(3,3))
        v=SimpleNamespace(seat=0,turn=45,phase="robber",scores=(7,7,9,9),
                          hand_sizes=(4,5,2,3),actions=[a,b,c])
        bot=SimpleNamespace(score=lambda _,m: m.args[0]*10,beliefs=lambda _:None)
        with patch.object(t,"estimate",return_value=[.5]):
            q=t.menu(bot,v,a,50)
            self.assertEqual(q["actions"],[["robber",[2,1]],["robber",[2,2]]])
            self.assertEqual(q["direction"],"other>leader")
            v.actions=[a,c]
            self.assertIsNone(t.menu(bot,v,a,50))

    def test_no_labels_without_distinct_boards_in_each_regime(self):
        def rows(start):
            return [dict(seed=start+i,seat=i%4,order=i%6,strict=s,
                         menus=[dict(key="rival9",direction="other>leader")])
                    for s in (False,True) for i in range(22)]
        _,p=t.schedule(dict(fit=rows(100),hold=rows(200)))
        self.assertEqual([len(p[k]) for k in ("fit","hold")],[44,44])
        self.assertEqual(t.schedule(dict(fit=rows(100),hold=rows(200)[:-7]))[1],{})
