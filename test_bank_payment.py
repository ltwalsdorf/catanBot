import json
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import planning_bank_payment as p
from board import POINTS
from simulator import Action, COSTS, Game


class PaymentTests(unittest.TestCase):
    def setUp(self):
        g = Game(480)
        self.anchor = Action("bank", (0, 4))
        self.alt = Action("bank", (1, 4))
        self.other_target = Action("bank", (1, 3))
        self.v = replace(g.view(), seat=0, phase="main", robber=g.robber,
            buildings=(None,) * len(POINTS), hand=(4, 2, 0, 0, 0),
            bank=(12,) * 5, actions=(self.anchor, self.alt, self.other_target))

    def test_does_not_add_new_target(self):
        with patch.object(p, "rate_table", return_value=(4, 2, 4, 4, 4)):
            selected, details = p.choose_payment(self.v, self.anchor, ("efficiency", .03))
            self.assertEqual(selected, self.alt)
            self.assertEqual([x[1] for x in details[3]], [self.alt])

    def test_protects_city_and_followup_bank(self):
        # Keeping the wheat opens City immediately; spending it does not.
        v = replace(self.v, hand=(4,0,0,2,2), actions=(self.anchor, Action("bank",(3,4))))
        with patch.object(p, "rate_table", return_value=(4,4,4,2,4)), patch.object(
                p, "objectives", return_value=(("city", COSTS["city"]),)):
            a, details = p.choose_payment(v, self.anchor, ("coverage", 0))
        self.assertEqual(a, self.anchor)
        self.assertEqual((details[0], details[1], details[2], details[3]), (("city",),("city",),1,()))
        # The fallback can fund a buy when the short commodity is in stock.
        rates=(4,4,4,4,4)
        hand=(0,4,0,1,1)
        self.assertEqual(p.access(hand, (1,1,1,1,1), rates, (("buy",COSTS["buy"]),)),
                         (frozenset(),frozenset({"buy"})))
        self.assertEqual(p.access(hand, (1,1,0,1,1), rates, (("buy",COSTS["buy"]),)),
                         (frozenset(),frozenset()))

    def test_exchange_conserves_per_commodity(self):
        h,b=p.exchange(self.v.hand,self.v.bank,1,4,(4,2,4,4,4))
        self.assertEqual(h,(4,0,0,0,1))
        self.assertEqual(tuple(map(sum,zip(h,b))),tuple(map(sum,zip(self.v.hand,self.v.bank))))

    def test_dice_coverage_is_36_and_robber_removes_claim(self):
        v=self.v
        self.assertEqual(sum(row[0] for row in p.gains(v)),36)
        self.assertFalse(any(sum(row[1]) for row in p.gains(v)))

    def test_forecast_tolerates_exact_integer_counts_with_float_storage(self):
        goals=(("buy",COSTS["buy"]),)
        forecasts=((36,(0,0,1.0,0,0),(0,0,1.0,0,0)),)
        self.assertGreater(p.expected((1,0,0,1,1),(4,)*5,goals,forecasts,"balanced"), .4)

    def test_no_option_does_not_invent_payment(self):
        for v in (replace(self.v,phase="roll"),replace(self.v,actions=(self.anchor,self.other_target))):
            self.assertEqual(p.choose_payment(v,self.anchor,("city",0)),(self.anchor,None))

    def test_queued_winning_bank_not_replaced(self):
        data=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        data.update(architecture=p.ARCH,bank_payment={"mode":"city","margin":.018})
        bot=p.policy(1,0,data)
        bot.cert_turn=self.v.turn
        bot.cert_queue=(self.anchor,)
        with patch.object(p,"choose_payment",side_effect=AssertionError("protected")):
            self.assertEqual(bot.choose(self.v),self.anchor)
        self.assertIsNone(bot.payment_audit)

    def test_checkpoint_validation(self):
        for mode,margin in (("new",.2),("balanced",True),("balanced",float("nan")),("balanced",-1)):
            with self.assertRaises(ValueError):
                p.settings(dict(mode=mode,margin=margin))
