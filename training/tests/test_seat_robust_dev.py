import json
from pathlib import Path
from unittest import TestCase
from train_seat_robust_dev import mutate,selection


class SeatRobustDevTest(TestCase):
    def test_mutation_isolated_from_proof_and_market(self):
        p=Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json"
        base=json.loads(p.read_bytes())
        c=mutate(base,1,-1)
        self.assertGreater(c["parameters"]["buy_value"],base["parameters"]["buy_value"])
        self.assertLess(c["cards"]["plenty"],base["cards"]["plenty"])
        self.assertGreater(c["monopoly"]["patience"],base["monopoly"]["patience"])
        for k in ("winning_offer","commit_finish","trade_defense","trade_premium","architecture","snake"):
            self.assertEqual(c[k],base[k])
        self.assertEqual(mutate(base,0,0),base)
        with self.assertRaises(ValueError):
            mutate(base,2,0)

    def test_equal_pool_rewards_more_even_improvements(self):
        def row(seed, pattern):
            return [seed,[[w,0,0] for w in pattern]]
        data=dict(incumbent=[row(i,[0,0,0,0]) for i in range(4)],
                  concentrated=[row(i,[1,0,0,0]) for i in range(4)],
                  spread=[row(i,[int(i==s) for s in range(4)]) for i in range(4)])
        q=selection(dict(mixed=data,strict=data))
        self.assertEqual(q["concentrated"]["pooled"],q["spread"]["pooled"])
        self.assertGreater(q["spread"]["seat_robust"],q["concentrated"]["seat_robust"])
        self.assertEqual(q["spread"]["weighted_seats"],[.25]*4)
