import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from planning_discard_horizon import FEATURES,draws,horizon,options,policy
from simulator import Action,Game
from test_planning_opening_tempo import cfg

class DiscardHorizonTests(unittest.TestCase):
    def board(self,seed):
        g=Game(seed)
        for _ in range(16):g.step(g.legal_actions()[0])
        return g

    def test_one_roll_projection_matches_exact_public_shortage_rule(self):
        for seed in range(8945000,8945005):
            g=self.board(seed)
            for p in range(4):
                g.transfer(None,p,tuple(min(n,4) if i==(seed%5) else 0 for i,n in enumerate(g.bank)))
            public=g.view();expected=Counter()
            for number in range(2,13):
                replay=deepcopy(g);replay.dice=iter((number,))
                replay.step(Action("roll"))
                own=tuple(x-y for x,y in zip(replay.players[0].cards,public.hand))
                expected[own]+=6-abs(7-number)
            actual=draws(public.board,public.buildings,public.bank,0,public.robber)
            self.assertEqual(dict(actual),expected)
            for delay in range(4):self.assertAlmostEqual(sum(x[1] for x in horizon(actual,delay)),1.)

    def test_every_proposal_is_legal_and_does_not_use_private_data(self):
        g=self.board(8945010)
        for p in range(4):g.transfer(None,p,(2,2,2,1,1))
        g.dice=iter((7,));g.step(Action("roll"))
        for n in range(4):
            view=g.view();bot=policy(12,g.actor,cfg());anchor=bot.choose(view)
            base=options(view,anchor)
            self.assertTrue(base)
            for a,x,_,delay in base:
                self.assertEqual(delay,n)
                self.assertEqual(len(x),len(FEATURES))
                g.validate(a)
            deck=deepcopy(g);deck.deck.reverse()
            self.assertEqual(base,options(deck.view(),anchor))
            g.step(anchor);g.check_invariants()
        self.assertEqual(g.phase,"robber")
        self.assertFalse(options(g.view(),Action("discard",(1,1,1,1,0))))

    def test_candidate_cannot_change_main_or_robber(self):
        w=[0.]*len(FEATURES);w[7]=2
        model=cfg()|{"architecture":"planning-discard-horizon-v1",
             "discard_horizon":{"early_weights":w,"win_weights":w,"mix":.5,"floor":0,"stage":"all"}}
        baseline=policy(20,0,cfg())
        candidate=policy(20,0,model)
        g=self.board(8945011)
        g.dice=iter((7,));g.step(Action("roll"))
        for _ in range(6):
            v=g.view();self.assertNotEqual(v.phase,"discard")
            a=baseline.choose(v)
            self.assertEqual(a,candidate.choose(v))
            g.step(a)
            if g.actor!=0:break
