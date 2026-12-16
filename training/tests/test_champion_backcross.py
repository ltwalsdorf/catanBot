"""Check the archive experiment's isolation and directional arithmetic."""
import json
from pathlib import Path
import unittest
from types import SimpleNamespace

from audit_champion_backcross import summary
from simulator import Event, Offer

from train_champion_backcross import CONTROL, DONOR, GROUPS, PANELS, fitness, interactions, model

ROOT = Path(__file__).resolve().parents[2]


class ChampionBackcross(unittest.TestCase):
    def setUp(self):
        self.control, self.donor = (json.loads((ROOT/"docs/models"/(k+".json")).read_text())
                                    for k in (CONTROL,DONOR))

    def test_full_and_half_transfer_preserve_runtime(self):
        before = json.dumps(self.control)
        both = model(self.control,self.donor,(1,1,1),1.)
        self.assertEqual(both["parameters"],self.donor["parameters"])
        partial = model(self.control,self.donor,(0,1,0),.5)
        for key,c in self.control["parameters"].items():
            d=self.donor["parameters"][key]
            self.assertAlmostEqual(partial["parameters"][key],(c+d)/2 if key in GROUPS["expansion"] else c,7)
        for k,v in self.control.items():
            if k not in ("experiment","parameters"):
                self.assertEqual(partial[k],v)
        self.assertEqual(json.dumps(self.control),before)

    def test_refuses_different_finish_logic(self):
        self.donor["commit_finish"]["budget"]+=1
        with self.assertRaises(ValueError):
            model(self.control,self.donor,(1,1,1),1.)

    def test_main_effect_and_interaction(self):
        rows = {}
        for n in range(8):
            name=f"{n:03b}"
            a,b,c=map(int,name)
            rows[name if n else "incumbent"]=[[1,20+10*a+6*a*b+2*c,100,0,0]]
        effects=interactions(rows)
        self.assertAlmostEqual(effects["income"],.13)
        self.assertAlmostEqual(effects["income:expansion"],.03)
        self.assertAlmostEqual(effects["tactics"],.02)
        self.assertAlmostEqual(effects["three_way"],0.)

    def test_market_counts_only_confirmed_deals(self):
        cards=(1,0,0,0,0)
        twice=(0,2,0,0,0)
        game=SimpleNamespace(events=[
            Event("offer",(Offer(0,1,cards,twice),)),
            Event("accept",(1,)),
            Event("trade",(Offer(0,1,cards,twice),)),
            Event("trade",(Offer(2,0,cards,twice),)),
            Event("trade",(Offer(1,2,cards,twice),)),
            Event("bank_trade",(0,4,1)),
        ])
        info=summary(game,0)
        self.assertEqual([info[k] for k in ("confirmed","confirmed_as_maker","positive","negative",
                                            "cards_given","cards_received","net_cards","bank")],
                         [2,1,1,1,3,3,0,1])

    def test_fitness_and_disjoint_panels(self):
        a={"incumbent":[[1,2,4,0,0]],"child":[[1,3,4,0,0]]}
        b={"incumbent":[[1,3,4,0,0]],"child":[[1,2,4,0,0]]}
        self.assertTrue(fitness({"mixed":a,"strict":a},"child")["eligible"])
        self.assertFalse(fitness({"mixed":a,"strict":b},"child")["eligible"])
        a["child"][0][3]=1
        self.assertFalse(fitness({"mixed":a,"strict":a},"child")["eligible"])
        blocks=[set(range(seed,seed+n)) for seed,n,_ in PANELS.values()]
        self.assertEqual(len(set.union(*blocks)),sum(map(len,blocks)))


if __name__=="__main__":
    unittest.main()
