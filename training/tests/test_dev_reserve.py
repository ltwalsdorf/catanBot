import json
from pathlib import Path
from unittest import TestCase
from board import POINTS,EDGES
from planning_dev_reserve import ARCH,KEYS,cash_gain,configure,can_claim_road,policy
from run import Simulation

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"

class DevReserveTests(TestCase):
    def test_new_maritime_credit_reserves_construction_cards(self):
        goal=(("settlement",4.5),)
        before=(1,1,1,0,1)
        after=(1,1,1,0,3)
        rates=(4,4,4,4,3)
        stock=(5,5,5,5,5)
        self.assertEqual(cash_gain(before,after,goal,rates,stock,True),.64)
        self.assertEqual(cash_gain(before,after,goal,rates,stock,False),0.)
        self.assertEqual(cash_gain(before,after,goal,rates,(5,5,5,0,5),True),0.)
        self.assertEqual(cash_gain(before,(3,1,1,0,1),goal,(3,)*5,stock,True),0.)
        self.assertEqual(cash_gain(before,(1,1,1,1,1),goal,rates,stock,True),1.)

    def test_no_road_award_near_empty_network(self):
        self.assertFalse(can_claim_road((None,)*len(POINTS),(None,)*len(EDGES),0,None))

    def test_rules_are_unchanged_before_roll(self):
        cfg=json.loads(MODEL.read_text())
        patch=dict(zip(KEYS,(16,16,16,6,12,4,True)))
        model={**cfg,"architecture":ARCH,"dev_reserve":patch}
        seed=29
        sim=Simulation(seed,[policy(seed*4+p,p,model) for p in range(4)],resource_observers=True)
        adjusted=0
        for _ in range(2400):
            if sim.game.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.phase=="roll":self.assertIn(a.kind,("roll","knight"))
            adjusted=sum(t.changed_values for t in sim.bots)
            sim.advance(a)
        self.assertIsNotNone(sim.game.winner)
        self.assertGreater(adjusted,0)

    def test_configuration(self):
        w=dict(zip(KEYS,(10,10,10,5,9,0,False)))
        self.assertEqual(configure(w),tuple(w.values()))
        for x in ({**w,"plenty":25},{**w,"strict_bank":1},{**w,"knight":True},{**w,"plenty":float("nan")}):
            with self.assertRaises(ValueError):configure(x)
