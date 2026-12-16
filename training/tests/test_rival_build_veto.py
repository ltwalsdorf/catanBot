import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from board import EDGES
from planning_rival_build_veto import ARCH,case,select,policy
from simulator import Action,Game
from train_rival_build_veto import match


class VetoTest(TestCase):
    def offer(self):
        g=Game(2201)
        g.phase="main"
        g.buildings[EDGES[0][0]]=(0,1)
        g.transfer(None,0,(1,0,0,1,3))
        g.transfer(None,1,(0,0,0,1,0))
        g.step(Action("offer",(1,(1,0,0,0,0),(0,0,0,1,0))))
        return g

    def models(self,g):
        actor=tuple(g.players[0].cards)
        return SimpleNamespace(beliefs=lambda _: {actor:1},last_certificate=(),last_winning_quote=())

    def test_conditioned_veto_avoids_real_immediate_city(self):
        a=Action("accept")
        g=self.offer()
        v=g.view()
        info=case(self.models(g),v,a,False,[-4,0,0,0,0,0])
        self.assertEqual(info[0],1.)
        self.assertEqual(select(a,info,0,.45),Action("reject"))
        self.assertEqual(select(a,info,1,.45),a)
        g.step(a);g.step(Action("confirm"))
        city=next(x for x in g.legal_actions() if x.kind=="city")
        g.step(city)
        self.assertEqual(g.buildings[EDGES[0][0]],(0,2))
        g.check_invariants()
        h=self.offer()
        h.step(Action("reject"))
        self.assertFalse(any(x.kind=="city" for x in h.legal_actions()))

    def test_own_point_or_proof_keeps_accept(self):
        g=self.offer()
        v=g.view()
        bot=self.models(g)
        self.assertIsNone(case(bot,v,Action("accept"),True,[0]*6))
        bot.last_winning_quote=("protected",)
        self.assertIsNone(case(bot,v,Action("accept"),False,[0]*6))
        self.assertIsNone(case(self.models(g),replace(v,scores=(1,9,0,0)),Action("accept"),False,[0]*6))

    def test_unknown_risk_does_not_trigger_veto(self):
        g=self.offer()
        b=self.models(g)
        b.beliefs=lambda _:{}
        a=Action("accept")
        v=case(b,g.view(),a,False,[0]*6)
        self.assertIsNone(v[0])
        self.assertEqual(select(a,v,0,.1),a)

    def test_equal_activation_can_be_different_games(self):
        rows=[dict(seed=i,seat=0,rows=[dict(scores=(float(i>=12),float(i<12),0),
                       confirmed=False,rival_paid=[],own_paid=[])]) for i in range(24)]
        x=match({"ordinary":rows,"conservative":rows},.45)
        self.assertTrue(x["qualified"])
        for d in x["markets"].values():
            self.assertEqual(d["different_boards"],24)
            self.assertEqual(d["counts"]["posterior_edits"],d["counts"]["public_edits"])

    def test_constructed_bot_retains_inherited_main_weights(self):
        cfg=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg.update(architecture=ARCH,veto={"mode":0,"cut":.45,"public_weights":[0]*6})
        b=policy(4,0,cfg)
        self.assertIsInstance(b.weights.production,float)
        g=Game(2210)
        self.assertIn(b.choose(g.view()),g.legal_actions())
