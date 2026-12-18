import unittest
import training
import train_dual_point_menu_rank as t


class DualPointRankTest(unittest.TestCase):
    def test_plan_preserves_both_regimes_and_one_menu_per_game(self):
        rows=[dict(seed=i,order=i%6,seat=0,strict=u,menus={
            k:dict(token=str(i)+k,step=4,digest=str(i)) for k in ("dual","bridge")})
              for i in range(48) for u in (False,True)]
        planned=t.plan(rows)
        self.assertEqual(len(planned),4*t.CAP)
        self.assertEqual(len({(r["seed"],r["seat"],r["strict"]) for r in planned}),len(planned))
        self.assertEqual(sum(r["group"]=="dual" for r in planned),2*t.CAP)

    def test_context_vector_is_not_used_by_compact_head(self):
        a=[0.]*len(t.FEATURES)
        b=a.copy()
        b[-1]=3.
        menu={"actions":[dict(x=a),dict(x=b)]}
        compact=dict(scale=[1.]*5,weights=[1.]*5)
        sized=len(t.FEATURES)
        context=dict(scale=[1.]*sized,weights=[1.]*sized)
        self.assertEqual(t.choices(menu,{"compact":compact,"context":context}),{"compact":0,"context":1})
