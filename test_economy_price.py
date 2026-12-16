import json
from pathlib import Path
from unittest import TestCase

from train_economy_price import candidates,fit,PANELS,PACE,PRICE

class EconomyPrice(TestCase):
    def test_multiplicative_factorial_only_changes_intended_fields(self):
        c=json.loads(Path('docs/models/planning-robust-evolution-70.json').read_text())
        p=candidates(c)
        self.assertEqual(len(p),4)
        for name,cfg in p.items():
            for g,v in c.items():
                if not isinstance(v,dict):
                    self.assertEqual(v,cfg[g]);continue
                for k,w in v.items():
                    f=f"{g}.{k}"
                    table=PACE if f in PACE else PRICE
                    if f in table:
                        pos=name.startswith("expand") if table is PACE else name.endswith("repriced")
                        self.assertEqual(cfg[g][k]>w, (table[f]>0)==pos)
                    else:self.assertEqual(w,cfg[g][k])
        self.assertNotEqual(p["expand-repriced"]["parameters"],c["parameters"])

    def test_panels_disjoint_and_four_seats(self):
        ranges=[set(range(start,start+n)) for start,n,_ in PANELS.values()]
        self.assertEqual(sum(map(len,ranges)),len(set.union(*ranges)))
        self.assertEqual(PANELS["fit"][1]%6,0)

    def test_fit_rejects_bad_split_and_strict_losses(self):
        base=[[i,2,4,0,28] for i in range(24)]
        stable=[[i,3,4,0,30] for i in range(24)]
        uneven=[[i,4 if (i//6)%2==0 else 1,4,0,28] for i in range(24)]
        loss=[[i,0,4,0,20] for i in range(24)]
        result=fit({"incumbent":base,"stable":stable,"uneven":uneven,"strictloss":stable},
                   {"incumbent":base,"stable":base,"uneven":base,"strictloss":loss})
        self.assertTrue(result["stable"]["eligible"])
        self.assertFalse(result["uneven"]["eligible"])
        self.assertFalse(result["strictloss"]["eligible"])
