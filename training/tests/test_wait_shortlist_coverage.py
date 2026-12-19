from unittest import TestCase
from train_wait_shortlist_coverage import bucket, choose, coverage, select


class WaitShortlistCoverageTest(TestCase):
    def test_direction_and_clip_independent(self):
        self.assertEqual(bucket("end",-7),"end:near")
        self.assertEqual(bucket("end",-7.001),"end:wide")
        self.assertEqual(bucket("road",-6),"paid:near")
        self.assertEqual(bucket("buy",-8),"paid:wide")

    def test_board_counts_do_not_double_count_seats_or_stages(self):
        rows=[dict(seed=9,strict=False,menus={k:dict(opposite_actions=3)
                   for k in ("early/end:wide","middle/end:wide","early/paid:near")})
              for _ in range(2)]
        actual=coverage(rows)["0"]
        self.assertEqual(actual["end:wide"],dict(games=2,boards=1,three_or_more=1))
        self.assertEqual(actual["paid:wide"]["boards"],0)

    def test_one_board_cannot_fill_stratum(self):
        rows=[dict(seed=1,strict=b,seat=s,order=0,
                   menus={"early/end:wide":dict(stage="early")})
              for b in (False,True) for s in range(32)]
        self.assertEqual(select(rows,"fit"),[])

    def test_actor_ignores_simulator_metadata(self):
        model=dict(center=[0.],scale=[1.],weights=[0.,1.])
        self.assertEqual(choose(dict(x=[.05],strict=False),model),1)
        self.assertEqual(choose(dict(x=[.05],strict=True),model),1)
        self.assertEqual(choose(dict(x=[.03],strict=True),model),0)
