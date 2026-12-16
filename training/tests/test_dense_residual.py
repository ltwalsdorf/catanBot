from dataclasses import replace
from pathlib import Path
import json
from unittest import TestCase
from unittest.mock import patch
import planning_dense_residual as p
from simulator import Action,Game


class DenseResidualTests(TestCase):
    def setUp(self):
        data=json.loads(Path("experiments/challengers/153/challenger-153-dense-value.json").read_text())
        cfg=data["fit_configs"]["dense-strong"].copy()
        self.prior=p.read(cfg["dense_value"])
        cfg.update(architecture=p.ARCH,dense_residual={"weights":[.1]+[0.]*(p.SIZE-1),"threshold":.01})
        self.b=p.policy(0,0,cfg)
        self.b.last_winning_quote=()
        self.anchor=Action("bank",(0,1))
        self.alt=Action("bank",(0,2))
        self.v=replace(Game(744).view(),turn=16,phase="main",hand=(5,0,0,0,0),actions=(self.anchor,self.alt))

    def test_contrastive_dimensions_and_support(self):
        with patch.object(p,"candidates",return_value=((.10,self.alt),)):
            a,x,gain,_,_=p.prior_move(self.b,self.v,self.anchor,(tuple(0. for _ in self.prior[0]),13.,.07))
        self.assertEqual(a,self.alt)
        self.assertEqual(len(x),p.SIZE)
        self.assertAlmostEqual(gain,.1)
        self.assertEqual(sum(x[-len(p.DIRECTIONS):]),1.)

    @patch("planning_dense_residual.WinningOfferBot.choose")
    def test_single_replacement_per_turn(self,choose):
        choose.return_value=self.anchor
        with patch.object(p,"prior_move",return_value=(self.alt,(1.,)+tuple(0. for _ in range(p.SIZE-1)),.2,.2,.03)):
            self.assertEqual(self.b.choose(self.v),self.alt)
            self.assertEqual(self.b.choose(self.v),self.anchor)

    def test_certificate_and_pending_offer_ineligible(self):
        self.assertFalse(p.eligible(self.b,self.v,self.anchor,True))
        self.b.last_certificate=(self.anchor,)
        self.assertFalse(p.eligible(self.b,self.v,self.anchor,False))
        with self.assertRaises(ValueError):
            p.configure({"weights":[0.]*p.SIZE,"threshold":True})
