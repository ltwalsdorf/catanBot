"""Check production lotteries against actual payouts and keep the champion path intact."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest

from board import TILES
from planning_liquidity_option import ARCH, PIPS, ZERO, configure, lottery, option_value, pay, policy, production_claims
from simulator import Game

ROOT=Path(__file__).resolve().parents[2]


class LiquidityOptionTests(unittest.TestCase):
    def test_board_payout_matches_engine_on_all_36_rolls_and_pairs(self):
        g=Game(508)
        t=next(i for i,n in enumerate(g.board.numbers) if n==6)
        r=g.board.resources[t]
        v,w=TILES[t][0],TILES[t][2]
        g.buildings[v]=(0,2)
        g.buildings[w]=(1,1)
        g.transfer(None,2,tuple((17 if j==r else 8) for j in range(5)))
        table=production_claims(g.board,tuple(g.buildings),g.robber,0)
        for h in (1,2):
            actual=Counter()
            for first,weight in enumerate(PIPS,2):
                for second,p in (tuple(enumerate(PIPS,2)) if h==2 else ((None,1),)):
                    test=deepcopy(g)
                    test.dice=iter((first,second))
                    test.roll()
                    if h==2:
                        # Freeze post-seven decisions in this production-only forecast.
                        test.roll()
                    test.check_invariants()
                    actual[tuple(test.players[0].cards)]+=weight*p
            self.assertEqual(dict(lottery(table,tuple(g.bank),h)),dict(actual))
        self.assertEqual(pay(table[4],tuple(g.bank))[0][r],0)

    def test_single_player_partial_payout_and_joint_scarcity(self):
        bank=(2,1,0,0,0)
        own,stock=pay(((3,0,0,0,0),(0,2,0,0,0),(0,1,0,0,0)),bank)
        self.assertEqual(own,(2,0,0,0,0))
        self.assertEqual(stock,ZERO)
        own,stock=pay(((1,0,0,0,0),(2,2,0,0,0),(1,2,0,0,0)),bank)
        self.assertEqual(own,ZERO)
        self.assertEqual(stock,bank)

    def test_option_values_compare_nonlinear_project_readiness(self):
        almost=(0,0,0,2,2)
        guaranteed=(((0,0,0,0,1),36),)
        same_mean=((ZERO,18),((0,0,0,0,2),18))
        goals=(("city",5),)
        self.assertGreater(option_value(almost,goals,guaranteed,1,.4),
                           option_value(almost,goals,same_mean,1,.4))

    def test_zero_blend_matches_parent_and_configuration_is_bounded(self):
        c=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        base=policy(1,0,c)
        cfg={"horizon":2,"blend":0.,"bottleneck":.4}
        candidate=policy(1,0,{**c,"architecture":ARCH,"liquidity_option":cfg})
        game=Game(2)
        game.phase="main"; game.transfer(None,0,(2,1,1,1,2))
        v=game.view()
        self.assertEqual(candidate.build_progress(v,v.hand),base.build_progress(v,v.hand))
        self.assertEqual(candidate.choose(v),base.choose(v))
        for k,z in (("blend",float("nan")),("horizon",True),("bottleneck",1.25)):
            with self.assertRaises(ValueError):
                configure({**cfg,k:z})


if __name__=="__main__":
    unittest.main()
