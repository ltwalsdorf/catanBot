import json
from pathlib import Path
import unittest

from train_adversarial_league import ARMS, FACTORY, PANELS, TABLES, TABLE_ORDERS, fitness, mutate, SOURCES

ROOT=Path(__file__).resolve().parents[2]


class AdversarialLeagueTests(unittest.TestCase):
    def test_paired_minimum_not_just_best_table(self):
        a={"incumbent":[[3,2,4,0,0]],"child":[[3,3,4,0,0]]}
        b={"incumbent":[[3,2,4,0,0]],"child":[[3,1,4,0,0]]}
        self.assertFalse(fitness({"mixed":a,"hard":b},"child")["eligible"])
        self.assertLess(fitness({"mixed":a,"hard":b},"child")["fitness"],0)
        self.assertTrue(fitness({"mixed":a,"hard":a},"child")["eligible"])

    def test_training_specialists_are_exact_distinct_full_policies(self):
        classes=set()
        for alias,file in SOURCES.items():
            report=json.loads((ROOT/"experiments"/file).read_text())
            cfg=report.get("candidate") or report["diagnostic_candidate"]
            x=FACTORY[alias](7,0,cfg)
            classes.add(type(x).__name__)
            self.assertEqual(type(x).__module__,FACTORY[alias].__module__)
        self.assertEqual(len(classes),3)
        for k,v in TABLES.items():
            permutations=TABLE_ORDERS[k]
            self.assertEqual(len(set(permutations)),6)
            self.assertTrue(all(set(p)==set(v) for p in permutations))

    def test_chromosome_keeps_all_unrelated_heads_unchanged(self):
        base=json.loads((ROOT/"docs/models/planning-robust-evolution-70.json").read_text())
        delta=mutate(base,"space","city")
        self.assertNotEqual(base["parameters"],delta["parameters"])
        self.assertNotEqual(base["snake"],delta["snake"])
        self.assertEqual(set(delta),set(base)-{"experiment"})
        for k in delta.keys()-{"parameters","snake"}:
            self.assertEqual(base[k],delta[k])
        self.assertEqual(delta["parameters"]["army"],base["parameters"]["army"])

    def test_all_protocol_holds_use_distinct_boards(self):
        pool=[set(range(seed,seed+size)) for seed,size in PANELS.values()]
        self.assertEqual(len(set.union(*pool)),sum(map(len,pool)))
        self.assertEqual(set(ARMS),{"development","city","space","reserve","portable"})


if __name__=="__main__": unittest.main()
