"""The first-seven project loss agrees with legal discard enumeration."""
import json
from pathlib import Path
from random import Random
import unittest

from planning_project_insurance import ARCH,configure,policy,projected_loss,retained,spend
from resource_tracker import discard_choices
from simulator import Action, Game
from weighted_bot import hand_progress

ROOT=Path(__file__).resolve().parents[2]
GOALS=(("city",5.),("settlement",4.5))
ZERO=(0,)*5
SETTINGS=dict(depth=3,aversion=4.6,floor=.035,scope="all")


class ProjectInsuranceTests(unittest.TestCase):
    def test_retained_value_exact_for_discard_families(self):
        rng=Random(14597)
        for n in range(100):
            hand=[0]*5
            for _ in range(rng.randrange(8,18)):
                hand[rng.randrange(5)]+=1
            hand=tuple(hand)
            brute=max(hand_progress(tuple(h-x for h,x in zip(hand,d)),GOALS)
                      for d in discard_choices(hand,sum(hand)//2))
            self.assertAlmostEqual(retained(hand,GOALS),brute)

    def test_three_roll_absorbing_risk_for_blank_board(self):
        hand=(2,2,3,2,3)
        table=((ZERO,ZERO,ZERO),)*11
        loss=hand_progress(hand,GOALS)-retained(hand,GOALS)
        self.assertGreater(loss,0)
        for d in (1,2,3):
            self.assertAlmostEqual(projected_loss(table,(19,)*5,hand,GOALS,d),loss*(1-(5/6)**d))

    def test_maritime_and_buy_exactly_match_simulator(self):
        game=Game(77)
        game.phase="main"; game.turn=8
        game.transfer(None,0,(4,0,1,1,1))
        for a in (Action("bank",(0,1)),Action("buy")):
            value=spend(game.view(),a)
            game.step(a);game.check_invariants()
            self.assertEqual(value,(tuple(game.players[0].cards),tuple(game.bank)))

    def test_model_load_and_invalid_risk(self):
        config=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        base=policy(5,0,config)
        candidate=policy(5,0,{**config,"architecture":ARCH,"project_insurance":SETTINGS})
        self.assertEqual(candidate.finish,base.finish)
        self.assertEqual(candidate.insurance,(3,4.6,.035,"all"))
        for k,v in (("depth",4),("aversion",float("nan")),("scope","unsafe")):
            with self.assertRaises(ValueError):
                configure({**SETTINGS,k:v})


if __name__=="__main__":unittest.main()
