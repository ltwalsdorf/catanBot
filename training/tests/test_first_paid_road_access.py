from collections import Counter
import unittest

import train_first_paid_road_access as job


class FirstPaidRoadAccessTest(unittest.TestCase):
    def test_schedule_uses_all_seats_orders_and_styles(self):
        keys=job.jobs()
        self.assertEqual(len(set(keys)),672)
        self.assertEqual(set(Counter((o,p,s) for _,o,p,s in keys).values()),{14})

    def test_no_duplicate_board_per_style_and_cap(self):
        data=[dict(seed=s,strict=b,position={"step":1}) for s in range(20)
              for b in (False,True) for _ in range(4)]
        selected=job.selection(data)
        self.assertEqual(len(selected),24)
        self.assertEqual(len({(r["seed"],r["strict"]) for r in selected}),24)
