from unittest import TestCase
import replicate_temporary_calendar as lab


class TemporaryCalendarReplicationTest(TestCase):
    def test_balances_order_and_seats_in_each_block(self):
        rows=lab.jobs()
        self.assertEqual(len(rows),lab.BOARDS*8)
        for off in range(0,len(rows),48):
            sample=rows[off:off+48]
            self.assertEqual({(o,p,b) for _,o,p,b in sample},
                             {(o,p,b) for o in range(6) for p in range(4) for b in (False,True)})

    def test_ci_uses_per_board_denominator(self):
        p=lab.interval([2]*6,8)
        self.assertEqual(p,dict(gain=.25,lower=.25,upper=.25))

    def test_gain_and_positive_lower_bound_both_required(self):
        r={k:dict(interval=dict(gain=.02,lower=.01),balanced_block_net_wins=[0,2])
           for k in ("ordinary","conservative","pooled")}
        self.assertTrue(lab.qualifies(r))
        r["conservative"]["interval"]["gain"]=.014
        self.assertFalse(lab.qualifies(r))
        r["conservative"]["interval"]["gain"]=.02
        r["pooled"]["interval"]["lower"]=0
        self.assertFalse(lab.qualifies(r))
