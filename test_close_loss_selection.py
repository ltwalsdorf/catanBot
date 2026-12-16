import json
from pathlib import Path
from unittest import TestCase,mock

import train_close_loss_selection as fit


class CloseLossSelectionTest(TestCase):
    def test_half_fraction_balance_and_protected_subsystems(self):
        base=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        pop=fit.candidates(base)
        self.assertEqual(len(pop),8)
        for i in range(4):
            self.assertEqual(sum(k[i]=="+" for k in pop),4)
            for j in range(i):
                self.assertEqual(sum(k[i]==k[j]=="+" for k in pop),2)
        for cfg in pop.values():
            for field in ("winning_offer","commit_finish","trade_defense","architecture"):
                self.assertEqual(base[field],cfg[field])
            self.assertNotEqual(base["parameters"],cfg["parameters"])

    def test_exact_losing_points_do_not_count_winning_overshoot_or_unfinished(self):
        class Game:
            def __init__(self,winner,vp):
                self.winner=winner
                self.vp=vp
            def score(self,_,hidden):
                assert hidden
                return self.vp
        games=[Game(0,11),Game(0,7),Game(0,5),Game(None,3)]
        with mock.patch("run.simulate",side_effect=[(g,None) for g in games]), \
            mock.patch.object(fit.core,"seats_for",return_value=()):
            _,row=fit.play(("candidate",{},123,1,"strong"))
        self.assertEqual(row,[123,1,4,1,26,12])
        self.assertEqual(fit.loser_points([row]),6.)

    def test_shaping_can_change_sort_but_never_overrides_win_gate(self):
        p={"incumbent":[[1,2,4,0,30,10]],"one":[[1,3,4,0,34,4]],
           "two":[[1,3,4,0,39,9]],"lose":[[1,2,4,0,40,20]]}
        r=fit.rank(p,p,("one","two","lose"))
        self.assertEqual(r["one"]["win_only"],r["two"]["win_only"])
        self.assertGreater(r["two"]["augmented"],r["one"]["augmented"])
        self.assertFalse(r["lose"]["eligible"])

    def test_holdouts_do_not_overlap_and_orders_are_balanced(self):
        panels=[set(range(s,s+n)) for s,n,_ in fit.PANELS.values()]
        self.assertEqual(len(set.union(*panels)),sum(map(len,panels)))
        for k in ("fit","fit_strict","selection","selection_strict","screen","strong"):
            self.assertEqual(fit.PANELS[k][1]%6,0)
