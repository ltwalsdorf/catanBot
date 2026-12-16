from collections import Counter
import json
from pathlib import Path
import unittest

from planning_deck_depletion import BASE,DeckDepletionBot,composition,policy,settings
from simulator import Event,ResourceObservation
from train_deck_depletion import candidates


class DeckTest(unittest.TestCase):
    def test_control_and_finite_exhaustion(self):
        self.assertEqual(composition(Counter(),Counter(),False),tuple(n/25 for n in BASE))
        own=Counter(knight=2,point=1)
        spent=Counter(knight=12)
        self.assertEqual(composition(own,spent,False)[0],12/22)
        self.assertEqual(composition(own,spent,True)[0],0)
        self.assertAlmostEqual(sum(composition(own,spent,True)),1)
        self.assertIsNone(composition(own,Counter(knight=13),True))

    def test_observer_never_reads_hidden_draw(self):
        live=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg=candidates(live)["weight-9-public"]
        b=policy(1,0,cfg)
        self.assertIs(type(b),DeckDepletionBot)
        events=(Event("draw",(0,"roads"),(0,)),Event("draw",(2,"knight"),(2,)),
                Event("development",(2,"plenty")),Event("turn",(0,)))
        b.observe(ResourceObservation(0,(0,)*5,(0,)*4,(19,)*5,events))
        self.assertEqual(b.spent,Counter(plenty=1))

    def test_reject_bad_profiles(self):
        for x in ({},{"public":1,"weight":3},{"public":True,"weight":12.1},
                  {"public":True,"weight":float("nan")},{"public":True,"weight":True}):
            with self.assertRaises(ValueError):settings(x)

    def test_metrics_use_realized_label_only(self):
        from audit_deck_depletion import summarize
        row={"moves":[("buy",()),("end",()),("buy",())],"actual":"roads",
             "utility":[0,1,0,0,0],"f":[[.2]*5,[.2]*5,[0,1,0,0,0]]}
        r=summarize([{"rows":[row]}])
        self.assertEqual(r["contrasts"],1)
        self.assertEqual(r["metrics"][-1],dict(log_loss=0.,brier=0.,utility_mse=0.))
