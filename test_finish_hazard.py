from types import SimpleNamespace
from unittest.mock import patch
import unittest
from planning_finish_hazard import N,first_visit,probabilities,FinishHazardBot,configure
from planning_winning_offer import WinningOfferBot
from simulator import Action

class FinishHazardTests(unittest.TestCase):
    def test_next_two_visits_relative_to_active(self):
        self.assertEqual([first_visit(2,s,34) for s in range(4)],[36,37,34,35])
        self.assertEqual(first_visit(0,0,32),32)
    def test_monotone_and_finite_horizons(self):
        w=[[5.]+[0.]*(N-1),[-5.]+[0.]*(N-1)]
        p,q=probabilities(w,[1.]+[0.]*(N-1))
        self.assertGreater(p,.9)
        self.assertEqual(p,q)
        with self.assertRaises(ValueError):
            configure({"weights":w,"robber":3,"trade":1,"horizon":1.01})
    def test_certified_robber_suffix_skips_forecast(self):
        a=Action("robber",(2,None))
        with patch.object(WinningOfferBot,"__init__",return_value=None):
            b=FinishHazardBot(offer=(3,.12),hazard=(((0.,)*N,(0.,)*N),4.,3.,.4))
        b.cert_queue=(a,);b.last_certificate=();b.last_winning_quote=()
        with patch.object(WinningOfferBot,"choose",return_value=a),patch.object(b,"forecast") as predict:
            self.assertEqual(b.choose(SimpleNamespace()),a)
            predict.assert_not_called()
