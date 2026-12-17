from types import SimpleNamespace
from unittest import TestCase

import training
from validate_warm_switch import ARMS,can_switch,results


class WarmSwitchValidationTests(TestCase):
    def test_switch_only_once_at_clean_own_pre_roll(self):
        b=SimpleNamespace(cert_queue=())
        v=SimpleNamespace(turn=11,phase="roll",offer=None,seat=1)
        self.assertFalse(can_switch(b,v,1,False))
        v.turn=12
        self.assertTrue(can_switch(b,v,1,False))
        self.assertFalse(can_switch(b,v,1,True))
        self.assertFalse(can_switch(b,v,2,False))
        b.cert_queue=(object(),)
        self.assertFalse(can_switch(b,v,1,False))

    def test_strict_diagnostic_cannot_replace_ordinary_gate(self):
        rows=[dict(seed=1+strict,seat=i,strict=strict,arm=arm,win=int(strict and arm=="warm_switch"),
                   winner=0,switch_turn=None,vp=4)
              for strict in (False,True) for i in range(4) for arm in ARMS]
        r=results(rows)
        self.assertFalse(r["passed_initial_screen"])
        self.assertEqual(r["outcomes"]["strict"]["vs_incumbent"]["gain"],1.)
