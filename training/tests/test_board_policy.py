from random import Random
from unittest import TestCase

import training
from board import Board
from train_board_policy import IDS, audit, choice, features, fit


class BoardPolicyTests(TestCase):
    def test_board_features_do_not_require_game_state(self):
        b=Board.generate(Random(542))
        self.assertEqual(features(b,0)[:-3],features(b,3)[:-3])
        self.assertEqual(features(b,0)[-3:],[1.,0.,0.])
        self.assertEqual(features(b,3)[-3:],[0.,0.,0.])

    def test_both_heads_must_support_a_switch(self):
        rows=[dict(strict=s,x=[y],wins=[0,1,0,0] if y==1 else [1,0,0,0])
              for s in (False,True) for y in (0,1)]
        m=fit(rows)
        self.assertEqual(len(m["policy_ids"]),len(IDS))
        self.assertEqual(choice(m,[1]),1)
        self.assertEqual(choice(m,[0]),0)
        m["heads"][1][0][0]=-3.
        self.assertEqual(choice(m,[1]),0)

    def test_audit_compares_frozen_selector_to_fit_only_fixed_best(self):
        train=[dict(strict=s,x=[y],wins=[0,1,0,0] if y else [1,0,0,0])
               for s in (False,True) for y in (0,1)]
        rows=[dict(seed=1+int(s),seat=i,strict=s,x=[1],wins=[0,1,0,0])
              for s in (False,True) for i in range(4)]
        outcome=audit(rows,fit(train))
        self.assertEqual(outcome["ordinary"]["selected_wins"],4)
        self.assertEqual(outcome["strict"]["selected"],{IDS[1]:4})
