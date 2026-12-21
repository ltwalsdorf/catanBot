import unittest
import train_board_tape_budget as job


class BoardTapeBudgetTest(unittest.TestCase):
    def test_actual_corpus_branch_budgets_match_per_split(self):
        rows=job.history()
        total=sum(len(r["position"]["actions"])*3 for r in rows)
        for k in range(job.REPS):
            wide,deep,n=job.allocations(rows,k)
            self.assertEqual((len(wide),len(deep),n),(176,88,total))
        _,a,_=job.allocations(rows,0)
        _,b,_=job.allocations(rows,1)
        key=lambda r:(r["study"],r["seed"],r["strict"],r["seat"])
        self.assertFalse({key(r) for r,_ in a}&{key(r) for r,_ in b})

    def test_control_matches_edit_budget_without_labels(self):
        m=dict(scale=[1],w=[1])
        heads=dict(reps=[dict(wide=m,deep=dict(scale=[1],w=[-1]))],full=m)
        rows=[dict(strict=k,position=dict(x=[[x]],rollouts=[[[0,70],[1,70]]]*8))
              for k in (False,True) for x in (-.1,.4)]
        result=job.measure(rows,heads)
        for s in result.values():
            n=s[0]["wins"]
            self.assertEqual(n["wide_edits"],n["deep_equal_edits"])
            self.assertEqual(n["different"],2)
