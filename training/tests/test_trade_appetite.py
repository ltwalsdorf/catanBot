from dataclasses import replace
import json
from pathlib import Path
import unittest
from simulator import Action,Event,Offer,Game,bundle
from run import Simulation
from planning_trade_appetite import ARCH,FEATURES,History,config,features,policy,probability
from fit_trade_appetite import public_probe

ONE=bundle([0])
TWO=bundle([1,1])

class TradeAppetiteTests(unittest.TestCase):
    def test_public_asymmetry_and_neutral_counting(self):
        h=History()
        h.update([Event("offer",(Offer(0,1,TWO,ONE),)),
                  Event("reject",(1,)),Event("accept",(2,)),Event("cancel",(0,)),
                  Event("counter",(Offer(2,0,TWO,ONE),)),
                  Event("counter",(Offer(3,0,ONE,TWO),)),
                  Event("trade",(Offer(0,1,ONE,TWO),)),
                  Event("trade",(Offer(1,2,TWO,ONE),)),
                  Event("trade",(Offer(3,0,ONE,bundle([2])),))])
        self.assertEqual(h.total,[[0,1,0],[2,0,0],[0,0,1],[0,1,0]])

    def test_uses_public_player_totals_and_past_deals(self):
        g=Game(17)
        g.players[1].cards=[1,2,0,3,0]
        g.players[2].cards=[0,0,3,0,2]
        a=g.view(seat=0)
        h=History()
        h.update([Event("trade",(Offer(0,1,ONE,TWO),))])
        g.players[1].cards=[0,0,6,0,0]
        b=g.view(seat=0)
        self.assertEqual(features(a,h,1,0,ONE,TWO),features(b,h,1,0,ONE,TWO))
        self.assertNotEqual(features(a,h,1,0,ONE,TWO),features(b,History(),1,0,ONE,TWO))
        self.assertEqual(probability([0.]*len(FEATURES),features(a,h,1,0,ONE,TWO)),.5)

    def test_probe_is_legal_and_transactional(self):
        class R:
            def __init__(self):
                self.seen=0
            def observe(self,v):
                self.seen+=len(v.events)
            def choose(self,v):
                assert self.seen==1
                return Action("accept")
        sim=Simulation(48,[R() for _ in range(4)],resource_observers=True)
        g=sim.game
        g.phase="main"
        g.transfer(None,0,ONE)
        g.transfer(None,1,TWO)
        before=g.view(seat=0)
        rng=g.rng.getstate()
        self.assertEqual(public_probe(sim,1,ONE,TWO),(1,1))
        self.assertEqual(public_probe(sim,2,ONE,TWO),(0,0))
        self.assertEqual(before,g.view(seat=0))
        self.assertEqual(rng,g.rng.getstate())
        self.assertFalse(g.events)
        self.assertEqual(sim.offsets,[0]*4)
        self.assertEqual([r.seen for r in sim.bots],[0]*4)
        g.check_invariants()

    def test_config_is_bounded_and_delegates(self):
        with self.assertRaises(ValueError):config({})
        data=dict(weights=[0.]*len(FEATURES),context=[0.]*len(FEATURES),blend=.75,floor=.2,anchor=.4)
        self.assertEqual(config(data)[2:],(.75,.2,.4))
        control=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.assertEqual(type(policy(18,0,control)).__name__,"WinningOfferBot")
        self.assertEqual(type(policy(18,0,{**control,"architecture":ARCH,"trade_appetite":data})).__name__,"AppetiteBot")
        data["weights"][1]=float("inf")
        with self.assertRaises(ValueError):config(data)

if __name__=="__main__":unittest.main()
