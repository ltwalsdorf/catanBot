import unittest
import training
import train_monopoly_equal_intake_rank as t


class MonopolyEqualIntakeRankTest(unittest.TestCase):
    def test_only_probably_funded_points_count(self):
        city=t.COSTS["city"]
        other=(1,1,0,0,1)
        hands={city:3.,other:1.}
        self.assertEqual(t.loss(hands,("city",),next(i for i,x in enumerate(city) if x==3)),.75)
        self.assertEqual(t.loss(hands,("city",),city.index(0)),0.)
        self.assertEqual(t.loss({},("city",),2),0.)
        both=tuple(x+y for x,y in zip(t.COSTS["city"],t.COSTS["settlement"]))
        # Ore removal does not deny the funded settlement.
        ore=next(i for i,x in enumerate(t.COSTS["city"]) if x==3)
        self.assertEqual(t.loss({both:1.},("city","settlement"),ore),0.)

    def test_sources_use_disjoint_boards_and_balance(self):
        j=t.schedule(t.BAND)
        self.assertEqual(len(j["fit"]),1152)
        self.assertFalse({r[0] for r in j["fit"]}&{r[0] for r in j["hold"]})
        for rows in j.values():
            n=t.Counter((j,s,strict) for _,j,s,strict in rows)
            self.assertEqual(set(n.values()),{24})
            self.assertEqual(len(n),48)

    def test_rank_cannot_switch_to_unmatched_bulk_intake(self):
        n=len(t.FEATS)
        m={"arms":[{"x":[0.]*n},{"x":[0.]*n},{"x":[20.]*n}]}
        self.assertEqual(t.decide(m,dict(scale=[1.]*(n+1),coeff=[0.,*([1.]*n)])),0)
