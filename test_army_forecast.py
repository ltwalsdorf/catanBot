import json
from dataclasses import replace
from pathlib import Path
import unittest
from planning_army_forecast import ARCH,FEATURES,PublicDev,base_probability,configure,expected,features,policy,pool
from simulator import Event,Game

class ArmyForecastTests(unittest.TestCase):
    def test_public_age_intervals_do_not_consume_new_purchase(self):
        h=PublicDev()
        h.update([Event("buy",(2,())),Event("turn",(1,)),Event("buy",(2,())),
                  Event("turn",(2,)),Event("buy",(2,())),
                  Event("development",(2,"knight")),Event("draw",(2,"point"),(2,))])
        self.assertEqual(h.buys[2],[[1,2],[0,2]])
        self.assertEqual(h.used,{"knight":1})

    def test_uncertain_knight_counts_and_old_holder_win_ties(self):
        self.assertAlmostEqual(base_probability({"knight":2,"point":3},2),.7)
        self.assertEqual(base_probability({"knight":0,"point":3},2),0.)
        self.assertAlmostEqual(expected((3,3,0,0),0,0,(.5,0.,0.)),.35)
        self.assertAlmostEqual(expected((3,3,0,0),0,0,(.5,0.,0.),now=True),1.)
        self.assertAlmostEqual(expected((2,3,0,0),1,0,(0.,0.,0.),now=True),-.3)

    def test_opponent_card_ids_never_affect_public_features(self):
        g=Game(30);h=PublicDev()
        g.players[0].development=[("knight",0)]
        g.players[1].development=[("point",0),("roads",0)]
        v0=g.view(seat=0)
        g.players[1].development=[("knight",0),("knight",0)]
        v1=g.view(seat=0)
        self.assertEqual(features(v0,h,1),features(v1,h,1))
        self.assertNotEqual(pool(v1,h),pool(replace(v1,development=(("point",0),)),h))

    def test_validation_and_legacy_factory(self):
        control=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.assertEqual(type(policy(14,0,control)).__name__,"WinningOfferBot")
        d=dict(weights=[0.]*len(FEATURES),knight=1.5,buy=.8,shrink=.2)
        self.assertEqual(type(policy(14,0,{**control,"architecture":ARCH,"army_forecast":d})).__name__,"ArmyForecastBot")
        d["knight"]=float("nan")
        with self.assertRaises(ValueError):configure(d)

if __name__=="__main__":unittest.main()
