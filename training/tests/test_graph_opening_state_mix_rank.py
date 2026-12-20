import unittest

import train_graph_opening_state_mix_rank as job


class OpeningMixTest(unittest.TestCase):
    def test_legal_actual_divergent_opening_and_replay(self):
        init,_=job.setup()
        job.core.core.init(*init)
        for j in job.jobs("fit")[:28]:
            row=job.run_source(j)
            self.assertEqual(len(row["opening"]),2)
            if j[-1] and row["menus"]:
                break
        else:
            self.fail("No actual Graph-generated menu encountered")
        self.assertTrue(any(a!=b for a,b in row["opening"]))
        p={**{k:row[k] for k in job.KEYS},"opening":row["opening"],
           "position":next(iter(row["menus"].values()))}
        self.assertEqual(len(p["position"]["x"]),64)
        self.assertEqual(job.label((p,1)),job.label((p,1)))
        sibling={**p,"donor":False}
        self.assertFalse(set(job.tapes(p,6))&set(job.tapes(sibling,6)))

    def test_disjoint_equal_sampling_and_fit_counts(self):
        fit,hold=map(job.jobs,("fit","hold"))
        self.assertFalse({r[0] for r in fit}&{r[0] for r in hold})
        self.assertEqual(len(hold),job.BOARDS*16)
        rows=[{"strict":s,"donor":d,"position":{"stage":st,"x":[1,i],"rollouts":[[[0,30],[1,29]]],
               "tapes":[0]}} for s in (False,True) for d in (False,True) for st in job.design.STAGES
              for i in range(6)]
        m=job.fit(rows)
        self.assertEqual({x["fit_menus"] for x in m.values()},{24})
        for x in job.metrics(rows,m).values():
            self.assertEqual(x["mixed_edits"],x["matched_edits"])

    def test_gate_does_not_pass_an_identical_ranker(self):
        cells={k:dict(disagreement=0,natural=4,alternate=5,incumbent_only=4,matched=5,
                      mixed=5,mixed_first=0,mixed_second=1) for k in ("0/0","0/1","1/0","1/1")}
        self.assertFalse(job.gate(cells))
