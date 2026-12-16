import itertools
import unittest
from board import TOUCHES
from planning_opening_cashflow import (FEATURES,exact_launch,options,policy,production_signature,
                                       project_cost,read_cashflow,second_options)
from simulator import COSTS,Game,ZERO,bundle,covers
from test_planning_trade_defense import RELEASE


def position(seed,picks):
    g=Game(seed)
    for _ in range(2*picks):
        g.step(g.legal_actions()[0])
    return g


class CashflowTests(unittest.TestCase):
    def test_correlated_tile_payouts_are_not_treated_as_independent(self):
        wood,brick=bundle([0]),bundle([1])
        both=bundle([0,1])
        paired=((ZERO,31),(both,5))
        separate=((ZERO,26),(wood,5),(brick,5))
        p=project_cost(ZERO,paired,COSTS["road"])
        q=project_cost(ZERO,separate,COSTS["road"])
        self.assertAlmostEqual(p[0],1-(31/36)**4)
        self.assertAlmostEqual(q[0],1-2*(31/36)**4+(26/36)**4)
        self.assertGreater(p[0],q[0])

    def test_dp_matches_four_roll_enumeration_with_actual_launch(self):
        g=position(883,4);v=g.view();b=policy(4,v.seat,RELEASE)
        a=v.actions[0]
        first,second,_=second_options(v,a.args[0],b.lookahead)[0]
        h=exact_launch(g.board,second)
        sig=production_signature(g.board,first,second)
        self.assertEqual(sum(n for _,n in sig),36)
        exact=0.
        for row in itertools.product(sig,repeat=4):
            final=tuple(n+sum(x[r] for x,_ in row) for r,n in enumerate(h))
            if covers(final,COSTS["city"]):
                p=1.
                for _,n in row:p*=n/36.
                exact+=p
        self.assertAlmostEqual(project_cost(h,sig,COSTS["city"])[0],exact)
        g.step(a)
        self.assertEqual(tuple(g.players[v.seat].cards),h)

    def test_overlap_on_same_hex_pays_both_buildings_and_seven_pays_none(self):
        g=Game(77)
        tile=next(t for t,r in enumerate(g.board.resources) if r is not None)
        a,b=[v for v,ts in enumerate(TOUCHES) if tile in ts][:2]
        # Adjacent pair is a unit fixture to isolate the payout arithmetic.
        sig=production_signature(g.board,a,b)
        self.assertGreaterEqual(dict(sig).get(ZERO,0),6)
        self.assertTrue(any(x[g.board.resources[tile]]>=2 for x,n in sig))

    def test_legal_choices_preserve_portfolio_floors(self):
        matches=0
        for seed in range(15,30):
            g=position(seed,4);v=g.view();b=policy(seed,v.seat,RELEASE)
            a=b.choose(v)
            for alt,d,signal in options(b,v,a):
                g.validate(alt)
                self.assertEqual(len(d),len(FEATURES))
                self.assertGreaterEqual(d[12],-.72000001)
                self.assertGreaterEqual(d[17],-.95000001)
                self.assertGreater(signal,.018)
                matches+=1
        self.assertGreater(matches,0)

    def test_reject_invalid_config(self):
        with self.assertRaises(ValueError):
            read_cashflow({"weights":[0.]*len(FEATURES),"floor":True})


if __name__=="__main__":unittest.main()
