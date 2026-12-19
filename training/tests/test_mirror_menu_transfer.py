from unittest import TestCase
import train_mirror_menu_transfer as lab


def fake():
    return [dict(seed=10+i,order=i%6,seat=p,mirror=m,strict=s,menus={"bank>end":{},"end>buy":{}})
            for i in range(6) for p in range(4) for m,s in lab.GROUPS]


class TestMirrorTransfer(TestCase):
    def test_coverage_counts_boards_not_seats(self):
        self.assertEqual(lab.coverage(fake()),{"bank>end":[6]*4,"end>buy":[6]*4})

    def test_schedule_keeps_unique_board_per_direction_and_unique_trajectory(self):
        data=lab.schedule(fake(),["bank>end","end>buy"],4)
        self.assertEqual(len(data),32)
        self.assertEqual(len({tuple(r[k] for k in lab.KEYS) for r in data}),32)
        for d in ("bank>end","end>buy"):
            for m,s in lab.GROUPS:
                self.assertEqual(len({r["seed"] for r in data if (r["direction"],r["mirror"],r["strict"])==(d,m,s)}),4)

    def test_support_failure_does_not_silently_reduce_quota(self):
        self.assertEqual(lab.schedule(fake(),["bank>end"],7),[])

    def test_equal_budget_fit_and_scoring(self):
        rows=lab.schedule(fake(),["bank>end"],4)
        for r in rows:
            win=int(r["mirror"])
            r["position"]={"rollouts":[[[0,50],[win,50]]]*4,"x":[float(r["seat"])]}
        model=lab.fit_heads(rows)
        self.assertEqual({k["fit_positions"] for k in model["heads"].values()},{8})
        counts=lab.metrics(rows,model)
        self.assertEqual(counts["1:1"]["pairs"],16)
        self.assertEqual(counts["1:1"]["always"],16)
        self.assertEqual(counts["0:0"]["always"],0)
