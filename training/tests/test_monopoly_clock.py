import json
from pathlib import Path
from unittest import TestCase
from planning_monopoly_clock import ARCH,FEATURES,PublicFlow,adjust_features,configure,forecast,features,policy
from simulator import Event,Game,bundle

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"

class MonopolyClockTests(TestCase):
    def test_public_flow_keeps_turns_and_excludes_own_spend(self):
        t=PublicFlow(0)
        t.update((Event("gain",(1,bundle([0,0]))),Event("buy",(0,bundle([3,4,2]))),
                  Event("bank_trade",(2,bundle([0]*4),bundle([3]))),
                  Event("turn",(1,)),Event("buy",(3,bundle([3,4,2])))))
        self.assertEqual(t.recent(0),(2,4,4))
        self.assertEqual(t.recent(3),(1,1,1))
        self.assertEqual(t.recent(4),(0,1,1))
        self.assertEqual(t.turn,1)

    def test_conserved_rival_stock_and_clamped_predictions(self):
        g=Game(6);g.phase="main";g.turn=8
        g.transfer(None,0,bundle([1,1]))
        g.transfer(None,2,bundle([1,1,1]))
        v=g.view();t=PublicFlow(0)
        self.assertEqual(forecast(v,t,1,(0.,)*len(FEATURES)),3)
        self.assertEqual(features(v,t,1)[1],3/8)
        self.assertEqual(forecast(v,t,1,(19.,)*len(FEATURES)),19)
        self.assertEqual(forecast(v,t,1,(-19.,)*len(FEATURES)),0)
        x=(1.,)*len(FEATURES)
        self.assertEqual(sum(adjust_features(x,"economy")),len(FEATURES)-3)

    def test_zero_head_uses_incumbent_scores_and_respects_phase(self):
        cfg=json.loads(MODEL.read_text())
        cand={**cfg,"architecture":ARCH,
              "monopoly_clock":{"weights":[0.]*len(FEATURES),"strength":0.,"model":"flow"}}
        b=policy(72,0,cand);c=policy(72,0,cfg)
        g=Game(6);g.phase="main";g.turn=8
        g.players[0].development=[("monopoly",0)];g.deck.remove("monopoly")
        g.transfer(None,1,bundle([0,0]))
        v=g.view()
        for x in v.actions:self.assertAlmostEqual(b.score(v,x),c.score(v,x))
        g.phase="roll"
        self.assertNotIn("monopoly",[x.kind for x in g.view().actions])

    def test_malformed_checkpoint(self):
        good={"weights":[0.]*len(FEATURES),"strength":1.,"model":"flow"}
        self.assertEqual(configure(good),(tuple(good["weights"]),1.,"flow"))
        for bad in ({**good,"strength":True},{**good,"model":"free"},{**good,"weights":[float("nan")]*len(FEATURES)}):
            with self.assertRaises(ValueError):configure(bad)
