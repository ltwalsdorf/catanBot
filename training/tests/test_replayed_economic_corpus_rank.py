import unittest

import train_replayed_economic_corpus_rank as job


class ReplayCorpusTest(unittest.TestCase):
    def test_pins_and_real_terminal_replay(self):
        init,pins=job.setup()
        job.core.core.init(*init)
        tasks=job.archive_jobs(pins)
        self.assertEqual({n for n,_ in tasks},set(job.PINS))
        for n in job.PINS:
            r=next(r for key,r in tasks if key==n)
            row=job.hrow((n,r))
            p=row["position"]
            self.assertEqual(len(p["x"]),len(p["actions"])-1)
            self.assertTrue(all(len(z)==64 for z in p["x"]))
            s,a,_=job.exact(r,n)
            self.assertEqual([job.branch(s,m,p["tapes"][0],r["seat"]) for m in a],p["rollouts"][0])

    def test_half_mass_and_two_alternatives_per_menu(self):
        def make(n,alternates):
            return dict(study=n,position=dict(x=[[-1,i] for i in range(alternates)],
                        rollouts=[[[0,20]]+[[1,21]]*alternates]))
        local=[make(0,1) for _ in range(3)]
        history=[make(n,1+n%2) for n in job.PINS]
        m=job.fit(local,history)
        self.assertAlmostEqual(m["balanced"]["local_weight"],.5)
        self.assertAlmostEqual(m["local"]["local_weight"],1)
        self.assertAlmostEqual(m["pooled"]["local_weight"],3/8)
        self.assertEqual(m["pooled"]["menus"],8)
