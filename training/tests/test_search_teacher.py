from unittest import TestCase

from audit_search_teacher import audit, choose, compare_budget


def row(k,outcomes):
    return dict(action=[k,[]],tapes=[[x] for x in outcomes])


class TestSearchTeacher(TestCase):
    def test_audit_tapes_never_affect_choice_and_tie_keeps_anchor(self):
        rows=[row("end",[1]*2+[0]*14),row("city",[1]*16)]
        self.assertEqual(choose(rows,None,2),0)
        self.assertEqual(choose(rows,None,8),1)
        rows[1]["tapes"][8:]=[[0]]*8
        self.assertEqual(choose(rows,None,8),1)

    def test_equal_budget_uses_same_contexts_and_disjoint_tapes(self):
        rows=[row("end",[0]*16),row("road",[0]*2+[1]*6+[1]*4+[0]*4),
              row("buy",[1]*2+[0]*6+[0]*4+[1]*4), row("bank",[0]*16)]
        source=dict(strict=False,fold="hold",seed=123,
                    position=dict(actions=rows,tapes=list(range(16))))
        d=audit([source],"budget_depth")["ordinary/hold"]
        b=audit([source],"budget_breadth")["ordinary/hold"]
        self.assertEqual(d["compared_rollouts"],b["compared_rollouts"])
        result=compare_budget([source])["ordinary/hold"]
        self.assertEqual(result["contexts"],1)
        self.assertEqual(result["net_depth_minus_breadth_half_1"],4)
        self.assertEqual(result["net_depth_minus_breadth_half_2"],-4)
