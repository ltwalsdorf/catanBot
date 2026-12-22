import unittest
import numpy as np
from train_wide_economic_corpus import SEEDS, BOARDS, QUOTA, KINDS, fit_models, pick, select, tapes

class WideCorpusTests(unittest.TestCase):
    def test_seed_bands_disjoint(self):
        sets=[set(range(s,s+BOARDS)) for s in SEEDS]
        self.assertEqual(len(set.union(*sets)),BOARDS*len(sets))

    def test_selection_balances_families_and_boards(self):
        rows=[]
        for s in (False,True):
            for b in range(BOARDS):
                rows.append(dict(seed=SEEDS[0]+b,strict=s,seat=b%4,order=b%6,
                    menus={k:dict(actions=[[k,[]]],stage=("early" if b%2 else "late"),step=1) for k in KINDS}))
        chosen=select(rows)
        for s in (False,True):
            part=[r for r in chosen if r["strict"]==s]
            self.assertEqual(len({r["seed"] for r in part}),len(KINDS)*QUOTA)
            for k in KINDS:
                self.assertEqual(sum(r["position"]["actions"][0][0]==k for r in part),QUOTA)

    def test_pairwise_fit_is_action_swap_equivariant(self):
        p=dict(x=[[1.,0.],[0.,1.]],context=[.2],
               rollouts=[[[0,8],[1,8]],[[0,8],[1,8]]])
        r=dict(position=p)
        a=fit_models([r])
        self.assertEqual(pick(p,a,"plain"),1)
        q=dict(p,x=p["x"][::-1],rollouts=[t[::-1] for t in p["rollouts"]])
        z=fit_models([dict(position=q)])
        self.assertTrue(np.allclose(a["plain"]["weights"],z["plain"]["weights"]))
        self.assertEqual(pick(q,z,"plain"),0)
