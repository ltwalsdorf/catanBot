from copy import deepcopy
import unittest
from planning_opening_portfolio import ARCH,ARMS,FEATURES,policy,vector
from simulator import Game
from test_planning_opening_tempo import cfg

class OpeningPortfolioTests(unittest.TestCase):
    def variant(self,mode="learned"):
        c=cfg()
        weights={k:[(.1 if k=="growth" and i==0 else 0.) for i in range(len(FEATURES))] for k in ARMS}
        experts={k:{**c["parameters"],"production":c["parameters"]["production"]+.20} for k in ARMS}
        return {**c,"architecture":ARCH,"opening_portfolio":{"experts":experts,"weights":weights,"floor":.03,"mode":mode}}

    def test_choice_is_per_game_and_preserves_the_finish_configuration(self):
        g=Game(9125000)
        c=self.variant()
        b=policy(35,0,c)
        anchor=policy(35,0,cfg())
        self.assertEqual(b.finish,anchor.finish)
        self.assertEqual(b.max_pay,anchor.max_pay)
        v=g.view()
        a=b.choose(v);g.validate(a);g.step(a)
        self.assertEqual(b.chosen_expert,"growth")
        self.assertEqual(vars(b.policy),c["opening_portfolio"]["experts"]["growth"])
        b.expert_weights["routes"]=tuple(1. for _ in FEATURES)
        g.validate(b.choose(g.view()))
        self.assertEqual(b.chosen_expert,"growth")

    def test_base_ablation_exactly_matches_older_bot(self):
        g=Game(9125001)
        b=policy(35,0,self.variant("base"))
        original=policy(35,0,cfg())
        for _ in range(2):
            v=g.view();a=b.choose(v)
            self.assertEqual(a,original.choose(v));g.step(a)

    def test_only_public_feature_values(self):
        g=Game(9125002)
        h=deepcopy(g);h.deck.reverse()
        h.rng.random()
        x=vector(g.view())
        self.assertEqual(len(x),len(FEATURES))
        self.assertEqual(vector(h.view()),x)
