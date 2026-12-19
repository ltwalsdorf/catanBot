import unittest
from collections import Counter
from types import SimpleNamespace

from simulator import Action
from train_midgame_economy_router import assign,choose,fit,metrics,shuffle_controls


class MidgameEconomyRouterTest(unittest.TestCase):
    def test_does_not_override_points_or_open_offers(self):
        road,city=Action("road",(0,)),Action("city",(0,))
        v=SimpleNamespace(phase="main",offer=None,seat=0,turn=28,scores=(3,4,5,3),
                          actions=(road,city))
        self.assertEqual(choose(None,v,road,"city"),road)
        v.actions=(road,Action("end"))
        v.offer=object()
        self.assertEqual(choose(None,v,road,"city"),road)

    def test_permutations_preserve_group_frequencies_and_only_use_eligible_games(self):
        rows=[dict(strict=strict,seat=seat,order=order,trigger=None if not i else [20,i,"city"])
              for strict in (False,True) for seat in range(4) for order in range(6)
              for i in range(4)]
        picks=[i%4%3 for i in range(len(rows))]
        def histogram(arms):
            return Counter((r["strict"],r["seat"],r["order"],a)
                           for r,a in zip(rows,arms,strict=True))
        reordered=list(shuffle_controls(rows,picks,copies=4))
        self.assertTrue(any(a!=picks for a in reordered))
        for a in reordered:
            self.assertEqual(histogram(a),histogram(picks))
            self.assertTrue(all(not k for r,k in zip(rows,a,strict=True) if r["trigger"] is None))

    def test_learning_uses_triggered_games_and_router_is_noop_without_trigger(self):
        anchor=[0,0,66]
        rows=[dict(strict=b,seat=0,order=0,trigger=t,x=x,outcomes=y) for b in (False,True)
              for t,x,y in ((None,None,[anchor]*3),
                            ([20,3,"city"],[1,1],[anchor,[1,1,65],anchor]),
                            ([20,3,"city"],[1,-1],[anchor,anchor,[1,1,65]]))]*30
        m=fit(rows)
        self.assertEqual(assign(rows,m)[:3],[0,1,2])
        for s in ("0","1"):
            out=metrics(rows,m)[s]
            self.assertEqual((out["games"],out["triggered"],out["router"],out["router_edited_games"]),
                             (90,60,60,60))
