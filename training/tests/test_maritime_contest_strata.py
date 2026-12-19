import unittest

from train_maritime_contest_strata import fit,groups,metrics,schedule


def rec(strict,contest,tape):
    return dict(strict=strict,position=dict(x=[int(contest),0]),outcomes=[tape]*5)


class MaritimeContestStrataTest(unittest.TestCase):
    def test_schedule_preserves_contested_exposure_and_uses_prevalence(self):
        open_row=rec(False,False,[[1,0,0,45],[0,0,0,45],[0,1,0,45]])
        dispute=rec(False,True,[[0,0,1,45],[0,0,1,45],[1,1,0,45]])
        mixed=[open_row]*3+[dispute]
        rows=mixed+[{**r,"strict":True} for r in mixed]
        cells=groups(rows)
        labeled=schedule(cells,1)
        self.assertEqual(len(labeled),4)
        model=fit(labeled)
        self.assertEqual(model["0"]["action"],0)
        self.assertEqual(model["1"]["action"],2)
        rate=metrics(labeled,model,cells)["prevalence_weighted"]["0"]
        self.assertEqual(rate["anchor"],.75)
        self.assertEqual(rate["stratified"],1.0)
        self.assertEqual(rate["settlement"],.25)

    def test_style_disagreement_blocks_rule_activation(self):
        n=[[0,0,1,45],[0,0,1,45],[1,1,0,45]]
        w=[[1,0,0,45],[0,0,1,45],[0,1,0,45]]
        rows=[rec(False,i,n) for i in (False,True)]+[rec(True,i,w) for i in (False,True)]
        self.assertEqual(fit(rows)["1"]["action"],0)
