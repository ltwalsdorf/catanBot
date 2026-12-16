import json
from pathlib import Path
from unittest import TestCase
from planning_road_completion import ARCH,FEATURES,configure,menu,policy
from run import Simulation

MODEL=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"

class RoadCompletionTests(TestCase):
    def setUp(self):
        self.cfg=json.loads(MODEL.read_text())

    def test_configuration_rejects_nan_and_extra_fields(self):
        data={"weights":[0.]*len(FEATURES),"floor":.03}
        self.assertEqual(configure(data),(tuple(data["weights"]),.03))
        for bad in ({**data,"extra":1},{**data,"floor":True},{**data,"weights":[float("nan")]*len(FEATURES)}):
            with self.assertRaises(ValueError):configure(bad)

    def test_paid_road_menu_has_legal_choices_and_respects_protection(self):
        seed=48
        sim=Simulation(seed,[policy(seed*4+p,p,self.cfg) for p in range(4)],resource_observers=True)
        found=False
        for _ in range(2400):
            if sim.game.winner is not None:break
            bot,v=sim.decision();a=bot.choose(v)
            if a.kind=="road":
                rows=menu(bot,v,a)
                if rows:
                    for b,x,old,new in rows:
                        self.assertNotEqual(b,a)
                        self.assertIn(b,v.actions)
                        self.assertEqual(len(x),len(FEATURES))
                        self.assertTrue(old or new)
                    self.assertEqual(menu(bot,v,a,protected=True),())
                    found=True;break
            sim.advance(a)
        self.assertTrue(found)

    def test_zero_head_chooses_identical_legal_actions(self):
        seed=49
        cand={**self.cfg,"architecture":ARCH,"road_completion":{"weights":[0.]*len(FEATURES),"floor":.08}}
        ref=Simulation(seed,[policy(seed*4+p,p,self.cfg) for p in range(4)],resource_observers=True)
        alt=Simulation(seed,[policy(seed*4+p,p,cand if p==2 else self.cfg) for p in range(4)],resource_observers=True)
        for _ in range(2400):
            if ref.game.winner is not None:break
            b,v=ref.decision();c,w=alt.decision()
            a=b.choose(v);self.assertEqual(a,c.choose(w))
            ref.advance(a);alt.advance(a)
        self.assertIsNotNone(ref.game.winner)
        self.assertEqual(ref.game.winner,alt.game.winner)
        self.assertGreater(alt.bots[2].shadow_calls,0)
        self.assertEqual(alt.bots[2].changed_values,0)
