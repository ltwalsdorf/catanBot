import unittest

import numpy as np
import training
import train_paid_move_transfer as t


def census(base,hold=False):
    return [dict(seed=base+i,seat=i%4,strict=s,order=i%6,
                 menus={k:dict(step=j,turn=30,x=[0.]*5+[i/30]*11+[0.]*7)
                        for j,k in enumerate(("bank>road","buy>city","buy>end","bank>bank"))
                        if not (j==1 and hold)})
            for s in (False,True) for i in range(36)]


class PaidMoveTransferTest(unittest.TestCase):
    def test_only_legal_cross_family_paid_directions_enter_plan(self):
        gate,p=t.schedule(dict(fit=census(100),hold=census(200)))
        self.assertEqual(gate["directions"],["buy>city","bank>road"])
        self.assertEqual([len(p[k]) for k in ("fit","hold")],[64,48])
        for rows in p.values():
            self.assertEqual(len({(r["seed"],r["seat"],r["strict"]) for r in rows}),len(rows))
            self.assertTrue(all(t.paid(r["direction"]) for r in rows))

    def test_insufficient_held_support_does_not_choose_another_direction(self):
        gate,p=t.schedule(dict(fit=census(100),hold=census(200,True)))
        self.assertIn("buy>city",gate["directions"])
        self.assertEqual(p,{})

    def test_zero_prior_matches_fresh_and_tapes_are_distinct(self):
        rows=[dict(seed=100+i,seat=1,strict=False,position=dict(step=90,x=[i/10,1.],
                   outcomes=[[[0,70],[i%2,68]]]*4)) for i in range(8)]
        zero=dict(center=[0.,0.],scale=[1.,1.],weights=[0.,0.,0.])
        model=t.fit(rows,zero)
        self.assertEqual(model["fresh"],model["transfer"])
        np.testing.assert_allclose([t.score(model,"fresh",q["position"]["x"]) for q in rows],
                                   [t.score(model,"transfer",q["position"]["x"]) for q in rows])
        self.assertFalse(set(t.keys(rows[0],8))&set(t.keys(dict(rows[0],strict=True),8)))
