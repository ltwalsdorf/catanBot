from unittest import TestCase
import numpy as np
from train_phase_adapter_rank import STAGES,design,fit_models,metrics,phase,select


class PhaseAdapterTest(TestCase):
    def test_stage_definitions(self):
        self.assertEqual(phase((3,4,5,4),0),"early")
        self.assertEqual(phase((4,4,5,4),0),"middle")
        self.assertEqual(phase((3,4,6,4),0),"middle")
        self.assertEqual(phase((3,4,7,4),0),"late")

    def test_adapter_uses_only_observed_stage_block(self):
        p={"stage":"middle","x":[2.,-4.]}
        x=design(p,[0,0],[2,2],"adapter")
        self.assertEqual(x.tolist(),[1.,1.,-2.,0.,1.,0.,0.,0.,1.,-2.,0.,0.])

    def test_fits_consuming_same_stage_source_labels(self):
        rows=[dict(strict=strict,position=dict(stage=st,x=[float(j),1.],
                   rollouts=[[[0,50],[int(st=="late"),50]]]*4))
              for strict in (False,True) for st in STAGES for j in range(5)]
        fit=fit_models(rows)
        self.assertEqual(len(fit["weights"]["shared"]),3)
        self.assertEqual(len(fit["weights"]["adapter"]),12)
        self.assertTrue(np.all(np.isfinite(fit["weights"]["adapter"])))
        out=metrics(rows,fit)
        self.assertEqual(out["0"]["total"]["positions"],15)
        self.assertEqual(out["1"]["by_stage"]["late"]["always"],20)

    def test_quotas_cannot_count_multiple_seats_as_independent_maps(self):
        rows=[dict(seed=20,seat=i%4,order=0,strict=bool(i%2),
                   menus={s+":"+a:{} for s in STAGES for a in ("wait","paid")}) for i in range(64)]
        self.assertEqual(select(rows,"fit"),[])
