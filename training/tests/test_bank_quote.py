import unittest

from planning_bank_quote import best_bank,position_value,configure
from simulator import COSTS

class BankQuoteTests(unittest.TestCase):
    def test_port_applies_to_payment_not_incoming(self):
        goal=(("city",6.),)
        holding=(0,0,2,2,2) # 2 sheep -> the final ore
        alt=best_bank(holding,(4,4,2,4,4),(1,1,1,1,1),goal,4)
        wrong_port=best_bank(holding,(4,4,4,4,2),(1,1,1,1,1),goal,4)
        self.assertEqual(alt,position_value(COSTS["city"],goal))
        self.assertEqual(wrong_port,position_value(holding,goal))
    def test_no_receipt_from_empty_bank_and_no_free_payment(self):
        goal=(("city",6.),)
        holding=(0,0,2,2,2)
        before=position_value(holding,goal)
        self.assertEqual(best_bank(holding,(4,4,2,4,4),(1,1,1,1,0),goal,4),before)
        self.assertEqual(best_bank(holding,(4,4,3,4,4),(1,1,1,1,1),goal,4),before)
    def test_invalid_discount_does_not_load(self):
        cfg={"rival_bank":.6,"own_bank":.4,"delay":1.2,"wider":0.,"pressure":1.}
        with self.assertRaises(ValueError):configure(cfg)
