from unittest import TestCase
import train_point_trade_recipient_rank as job


def row(d,strict,x,a,b):
    return dict(direction=d,strict=strict,x=x,pairs=[[[a,0,0,0,20],[b,0,0,0,20]]])


class TestPointTradeRecipientRank(TestCase):
    def test_tiny_paired_model(self):
        rows = [row("lower",False,[0.,0.],0,1),row("lower",False,[2.,0.],1,0)]
        m=job.fit(rows)
        self.assertEqual(m["base"],{"ordinary/lower":0})
        self.assertGreater(job.score(rows[0],m)[1],0)
        self.assertLess(job.score(rows[1],m)[1],0)
        self.assertEqual(m["weights"][1],0)

    def test_summary_counts_actual_edits_and_results(self):
        sample=[]
        for strict in (False,True):
            for seed in (1,2):
                sample.append(dict(row("lower",strict,[1.,0.],0,1),seed=seed))
        result=job.summarize(sample,job.fit(sample))
        for r in result.values():
            self.assertEqual((r["n"],r["anchor"],r["always"],r["base"],r["ranker"]),(2,0,2,2,2))
            self.assertEqual(r["edits"],[2,2])
