import unittest
from unittest.mock import patch
import training
import train_replicated_menu_teacher as t


class ReplicatedMenuTeacherTest(unittest.TestCase):
    def test_independent_tapes_and_common_keys(self):
        r=dict(seed=34847000,seat=0,strict=False,step=96)
        a={t.key(r,s,i) for s in ("discover","replicate","hold") for i in range(5)}
        b={t.key(dict(r,strict=True),s,i) for s in ("discover","replicate","hold") for i in range(5)}
        self.assertEqual(len(a),15)
        self.assertTrue(a.isdisjoint(b))
        self.assertEqual(t.key(r,"discover",1),t.key(r,"discover",1))

    def test_discovery_shortlists_exact_move_and_distinct_control(self):
        z=[[[1,20],[0,20],[1,21],[0,22]],[[0,30],[0,30],[1,31],[0,32]]]
        first,second=t.shortlist(z,"same menu")
        self.assertEqual(first,2)
        self.assertIn(second,(1,3))
        self.assertEqual(t.shortlist([[[1,20],[0,20]]],"two"),[1])

    def test_fit_does_not_train_on_discovery_outcomes(self):
        rows=[dict(strict=False,position={"actions":[[0],[1]]},indices=[0,1],
                   discovery=[[[0,10],[1,10]]],replication=[[[1,10],[0,10]]])]
        with patch.object(t,"vector",side_effect=lambda a,b,ctx:[a[0]-b[0]]):
            model=t.fit(rows,False)
            self.assertLess(model["weights"][0],0)
            rows[0]["discovery"]=[[[1,10],[0,10]]]
            self.assertEqual(t.fit(rows,False),model)
            self.assertEqual(t.choose(rows[0]["position"],model),0)
