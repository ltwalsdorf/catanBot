import unittest
import training
import train_card_tape_budget as t


class CardTapeBudgetTest(unittest.TestCase):
    def test_nested_design_is_equal_budget_not_equal_number_of_boards(self):
        census=[dict(seed=i,seat=i%4,order=i%6,strict=s,menus=[dict(key=d,card=k)
                     for d in t.t.DIRS for k in t.t.DEV]) for i in range(48) for s in (False,True)]
        p=t.schedule(dict(fit=census,hold=census))
        self.assertEqual([len(p[f]) for f in ("fit","hold")],[72,40])
        self.assertEqual(sum(r["deep"] for r in p["fit"]),24)
        self.assertFalse(any(r["deep"] for r in p["hold"]))
        a=[]
        for r in p["fit"]:
            n=t.DEEP if r["deep"] else t.THIN
            a.append({**r,"position":{**r["position"],"tapes":list(range(n)),"outcomes":list(range(n))}})
        v=t.views(a)
        self.assertEqual([sum(len(r["position"]["tapes"]) for r in v[k]) for k in t.ARMS],[288,288,96])
        self.assertTrue(all(r["position"]["tapes"]==list(range(t.THIN)) for r in v["prefix"]))
