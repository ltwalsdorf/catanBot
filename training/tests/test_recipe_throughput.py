from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from planning_recipe_throughput import add,two_receipts,throughput,ThroughputBot,validate
from planning_winning_offer import WinningOfferBot
from simulator import Action,COSTS

ZERO=(0,0,0,0,0)
class ThroughputTests(TestCase):
    def test_payment_cannot_be_reused(self):
        no_income=((ZERO,36),)
        unit=COSTS["buy"]
        self.assertAlmostEqual(throughput(no_income,unit,(0,0,2),True),.43)
        self.assertAlmostEqual(throughput(no_income,unit,(0,0,2),False),.43*(1+.76))
        self.assertAlmostEqual(throughput(no_income,add(unit,unit),(0,0,2),True),.43*(1+.76))

    def test_roll_mass_and_same_roll_claims(self):
        d=(1,1,0,0,0)
        probs=dict(two_receipts(((ZERO,30),(d,6))))
        self.assertEqual(probs,{ZERO:900,d:360,(2,2,0,0,0):36})

    def test_protected_pending_win_not_considered(self):
        a=Action("city",(3,)); b=ThroughputBot.__new__(ThroughputBot)
        b.cert_queue=(a,);b.cert_turn=20;b.throughput=(True,5.)
        with patch.object(WinningOfferBot,"choose",return_value=a),patch("planning_recipe_throughput.options") as gate:
            self.assertEqual(b.choose(NS(turn=20,actions=(a,))),a)
            gate.assert_not_called()

    def test_cannot_accept_bad_configuration(self):
        self.assertEqual(validate({"consume":True,"scale":5}),(True,5))
        for bad in ({"consume":1,"scale":5},{"consume":False,"scale":float("nan")},{}):
            with self.assertRaises(ValueError):validate(bad)
