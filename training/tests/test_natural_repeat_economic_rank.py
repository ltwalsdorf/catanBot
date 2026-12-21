import unittest

from train_natural_repeat_economic_rank import collect, features, jobs, tape_ids


class NaturalRepeatTests(unittest.TestCase):
    def test_repeat_needs_a_distinct_turn_in_same_direction(self):
        menus={"bank":[],"road":[]}
        self.assertFalse(collect(menus,"road",dict(turn=15,step=1)))
        self.assertFalse(collect(menus,"road",dict(turn=15,step=2)))
        self.assertFalse(collect(menus,"bank",dict(turn=19,step=3)))
        self.assertTrue(collect(menus,"road",dict(turn=23,step=4)))
        self.assertEqual([p["step"] for p in menus["road"]],[1,4])
        self.assertEqual(len(menus["bank"]),1)

    def test_tapes_differ_by_step_seat_and_market(self):
        r=dict(seed=19,seat=0,strict=False)
        a=tape_ids(r,{"step":35},6)
        for rr,i in [(r,36),({**r,"seat":1},35),({**r,"strict":True},35)]:
            self.assertFalse(set(a)&set(tape_ids(rr,{"step":i},6)))

    def test_context_ablation_and_disjoint_partitions(self):
        p={"x":[1,2,3,4,5]}
        self.assertEqual(features(p,1,"pooled"),p["x"])
        self.assertEqual(features(p,0,"context"),p["x"]+[0]*5)
        self.assertEqual(features(p,1,"context"),p["x"]+[1,1,2,3,4])
        self.assertFalse({k[0] for k in jobs("fit")}&{k[0] for k in jobs("hold")})
