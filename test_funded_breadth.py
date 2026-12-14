from dataclasses import replace
from pathlib import Path
from random import Random
import json
import unittest
from planning_funded_breadth import ARCH,POINTS,after,comparison,config,policy,recipes
from planning_certified_finish import initial,steps
from run import Bot,Simulation
from simulator import Action,COSTS,Game,covers


class BreadthTests(unittest.TestCase):
    def test_exact_joint_recipes_match_exhaustive_legal_two_steps(self):
        sim=Simulation(1077,[Bot(i+31) for i in range(4)])
        rng=Random(648)
        count=0
        for j in range(1250):
            if sim.game.winner is not None:break
            bot,v=sim.decision()
            if v.phase=="main" and v.offer is None and j%4==0:
                h=tuple(rng.randrange(8) for _ in range(5))
                root=replace(initial(v),hand=h)
                r1,r2=recipes(root.buildings,root.roads,v.seat)
                branches=tuple(a for a in steps(root,v.seat,v.board,bank=False) if a.kind in POINTS)
                reachable2=any(b.kind in POINTS for a in branches
                    for b in steps(after(root,v,a),v.seat,v.board,bank=False))
                self.assertEqual(any(covers(h,c) for c in r1),bool(branches))
                self.assertEqual(any(covers(h,c) for c in r2),reachable2)
                count+=1
            sim.advance(bot.choose(v))
        self.assertGreater(count,12)

    def test_bank_conserves_resources_and_no_end_replacement(self):
        v=replace(Game(901).view(),phase="main",hand=(4,0,0,0,0))
        end=Action("end"); bank=Action("bank",(0,1))
        v=replace(v,actions=(end,bank))
        d=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        b=policy(1,0,{**d,"architecture":ARCH,"funded_breadth":dict(mode="joint",horizon=1,weight=5.,margin=0.)})
        self.assertEqual(comparison(b,v,bank),(bank,None))
        self.assertEqual(comparison(b,v,end),(end,None))
        x=after(initial(v),v,bank)
        self.assertEqual(tuple(map(sum,zip(x.hand,x.bank))),tuple(map(sum,zip(v.hand,v.bank))))

    def test_config_rejects_invalid_horizon(self):
        with self.assertRaises(ValueError):config(dict(mode="joint",horizon=True,weight=2.,margin=.2))
