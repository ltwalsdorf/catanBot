import unittest

from simulator import Action, COSTS
import train_post_exchange_receipt_rank as job


class ReceiptTest(unittest.TestCase):
    def test_dependency_is_defined_by_pre_trade_quantity(self):
        k=next(i for i,q in enumerate(COSTS["road"]) if q)
        before=list(COSTS["road"])
        before[k]-=1
        self.assertTrue(job.uses(Action("road",(1,)),dict(take=k,before=before)))
        self.assertFalse(job.uses(Action("end"),dict(take=k,before=before)))
        before[k]+=1
        self.assertFalse(job.uses(Action("road",(1,)),dict(take=k,before=before)))

    def test_exact_divergent_menu_replay(self):
        init,_=job.setup()
        job.core.core.init(*init)
        for j in job.jobs("fit")[:160]:
            r=job.source_trace(j)
            if r["menus"]:
                break
        else:
            self.fail("Need at least one actual receipt contrast")
        data={**{k:r[k] for k in job.KEYS},"position":next(iter(r["menus"].values()))}
        p=data["position"]
        self.assertEqual(len(p["x"]),19)
        self.assertEqual(len(p["h"]),16)
        self.assertEqual(job.label((data,1)),job.label((data,1)))
        self.assertEqual(p["prior"]["step"]+1,p["step"])

    def test_fit_equal_number_of_edits(self):
        rows=[dict(strict=s,position=dict(x=[1.0],h=[h],key="four-five:reserve>spend",tapes=[0,1],
                   rollouts=[[[int(h<0),30],[int(h>0),29]]]*2)) for s in (False,True) for h in (1,-1)]
        stats=job.metrics(rows,job.fit(rows))
        for r in stats.values():
            self.assertEqual(r["matched_edits"],r["receipt_edits"])
            self.assertEqual((r["natural"],r["receipt"],r["tapes"]),(2,4,4))
