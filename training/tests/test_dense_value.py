from dataclasses import replace
from pathlib import Path
import json
from unittest import TestCase
from unittest.mock import patch
from planning_certified_finish import advance,initial
from planning_dense_value import ARCH,DIM,candidates,policy,read,sigmoid,state_vector
from simulator import Action,Game

class DenseValueTests(TestCase):
    def setUp(self):
        r=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.bot=policy(1,0,{**r,"architecture":ARCH,"dense_value":{"weights":[0.]*DIM,"mix":6.,"margin":.04}})

    def test_bank_payment_afterstate_and_observation_only(self):
        v=replace(Game(466).view(),hand=(4,0,1,0,0),phase="main")
        x=initial(v)
        a=Action("bank",(0,2))
        src=state_vector(v,x);dest=state_vector(v,advance(x,v.seat,v.board,a))
        self.assertEqual(len(src),DIM)
        self.assertLess(dest[8],src[8])
        self.assertEqual(dest,state_vector(replace(v,events=()),advance(x,v.seat,v.board,a)))

    def test_city_only_competes_with_points(self):
        src=Action("city",(0,))
        v=replace(Game(466).view(),phase="main",actions=(src,Action("road",(1,)),Action("settlement",(2,)),Action("end")))
        with patch.object(self.bot,"score",return_value=1.):
            self.assertEqual(candidates(self.bot,v,src),((0.,Action("settlement",(2,))),))

    def test_nonfinite_weights_declined(self):
        with self.assertRaises(ValueError):read(dict(weights=[float("nan")]*DIM,mix=13,margin=.07))
        self.assertEqual(sigmoid(0),.5)
