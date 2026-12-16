import unittest
from collections import defaultdict
from itertools import combinations_with_replacement
from math import factorial,prod
from random import Random
from pathlib import Path
import json

from board import Board, TOUCHES
from planning_launch_exchange import (
    configure, distribution, finance, fund, menu, policy, rates_of, select)
from simulator import Action, COSTS, bundle
from run import Simulation


class LaunchExchangeTests(unittest.TestCase):
    def test_exchange_keeps_the_recipe_reserve_and_one_resource_payment(self):
        city=COSTS["city"]
        wheat_port=rates_of((3,))
        self.assertTrue(fund((0,0,0,4,2),city,wheat_port))
        self.assertFalse(fund((0,0,0,3,2),city,wheat_port))
        self.assertFalse(fund((0,0,0,4,1),city,wheat_port))
        self.assertFalse(fund((1,1,1,3,2),city,rates_of((None,))))
        self.assertTrue(fund((0,0,0,5,2),city,rates_of((None,))))
        self.assertFalse(fund((0,0,0,5,2),city,rates_of(())))
        self.assertTrue(fund(city,city,rates_of(())))
        self.assertEqual(rates_of((None,1)),(3,2,3,3,3))

    def test_exact_joint_payout_distribution(self):
        board=Board.generate(Random(81388))
        first,second=next((a,b) for a,aa in enumerate(TOUCHES) for b,bb in enumerate(TOUCHES)
            if not set(aa)&set(bb) and any(board.numbers[t]==board.numbers[u] not in (None,0)
                                           for t in aa for u in bb))
        start=bundle([board.resources[t] for t in TOUCHES[second] if board.resources[t] is not None])
        outcomes=defaultdict(int)
        tiles=TOUCHES[first]+TOUCHES[second]
        for i in range(1,7):
            for j in range(1,7):
                outcomes[bundle([board.resources[t] for t in tiles if board.numbers[t]==i+j
                                 and board.resources[t] is not None])]+=1
        out=defaultdict(int)
        keys=tuple(outcomes)
        for combo in combinations_with_replacement(range(len(keys)),6):
            n=factorial(6)//prod(factorial(combo.count(i)) for i in set(combo))
            h=tuple(x+sum(keys[j][k] for j in combo) for k,x in enumerate(start))
            out[h]+=n*prod(outcomes[keys[j]] for j in combo)
        self.assertEqual(dict(distribution(board,first,second)),out)
        self.assertEqual(sum(out.values()),36**6)

    def test_model_config_and_select_match_on_fixture(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg.update(architecture="planning-launch-exchange-v1",launch_exchange={"mode":"port","weight":13.})
        edits=0
        for seed in range(7420,7432):
            s=Simulation(seed,[policy(seed*4+j,j,cfg) for j in range(4)],resource_observers=True)
            for i in range(16):
                actor,v=s.decision()
                ref=policy(seed*4+v.seat,v.seat,{**cfg,"architecture":"planning-winning-offer-v1"})
                ref.rng.setstate(actor.rng.getstate())
                a=ref.choose(v)
                rows=menu(actor,v,a)
                self.assertEqual(actor.choose(v),select(a,rows,13.,"port")[0])
                chosen=select(a,rows,13.,"port")[0]
                self.assertIn(chosen,v.actions)
                if chosen!=a:
                    self.assertEqual(v.phase,"setup_settlement")
                    self.assertEqual(sum(bool(b and b[0]==v.seat) for b in v.buildings),1)
                    edits+=1
                s.advance(chosen)
        self.assertGreater(edits,0)
        with self.assertRaises(ValueError):
            configure({"weight":float("nan"),"mode":"port"})
        self.assertEqual(select(Action("settlement",(1,)),(),13.,"bank"),
                         (Action("settlement",(1,)),None))


if __name__=="__main__":unittest.main()
