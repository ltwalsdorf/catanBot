import unittest
import training
from train_coverage_first_rank import FEATURES,capture,schedule
from simulator import Action
from types import SimpleNamespace


def synthetic(fold, directions):
    base=0 if fold=="fit" else 2000
    data=[]
    for strict in (False,True):
        for i in range(22):
            x=[0.]*len(FEATURES)
            x[5]=i%3
            x[6]=i%4
            menus={}
            for d,n in directions.items():
                if i<n:
                    menus[d]=dict(actions=[[k,[]] for k in d.split(">")],turn=20,step=2,
                                  x=x)
            data.append(dict(seed=base+i,seat=0,strict=strict,order=i%6,menus=menus))
    return data


class CoverageFirstTest(unittest.TestCase):
    def test_census_blocks_unseen_holdout_features_before_labels(self):
        f=synthetic("fit",{"buy>road":20})
        h=synthetic("hold",{"buy>road":7,"buy>city":20})
        gate,selected=schedule({"fit":f,"hold":h})
        self.assertEqual(gate["directions"],["buy>road"])
        self.assertFalse(selected)

    def test_fit_only_selects_then_caps_per_regime_and_preserves_boards(self):
        f=synthetic("fit",{"buy>road":20,"buy>city":10})
        h=synthetic("hold",{"buy>road":12,"buy>city":20})
        gate,selected=schedule({"fit":f,"hold":h})
        self.assertEqual(gate["directions"],["buy>road"])
        self.assertEqual(len(selected["fit"]),32)
        self.assertEqual(len(selected["hold"]),24)
        self.assertFalse({r["seed"] for r in selected["fit"]}&{r["seed"] for r in selected["hold"]})

    def test_no_terminal_when_directions_exhaust_same_positions(self):
        f=synthetic("fit",{"buy>road":20,"buy>city":20})
        h=synthetic("hold",{"buy>road":20,"buy>city":20})
        _,selected=schedule({"fit":f,"hold":h})
        self.assertFalse(selected)

    def test_stable_features_do_not_qualify(self):
        f=synthetic("fit",{"buy>road":20})
        h=synthetic("hold",{"buy>road":20})
        for r in f:
            for p in r["menus"].values():
                p["x"]=[1.]*len(FEATURES)
        gate,selected=schedule({"fit":f,"hold":h})
        self.assertFalse(gate["directions"])
        self.assertFalse(selected)

    def test_protected_paid_win_never_enters_census(self):
        a,b=Action("end"),Action("city",(0,))
        view=SimpleNamespace(phase="main",offer=None,scores=(7,6,5,4),seat=0,actions=(a,b))
        bot=SimpleNamespace(score=lambda v,j: 100 if j==b else 0)
        self.assertEqual(capture(bot,view,a,{},0),{})
