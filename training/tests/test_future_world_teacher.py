from collections import Counter
from copy import deepcopy
from random import Random
from types import SimpleNamespace
from unittest import TestCase

import training
from audit_future_world_teacher import summarize
from collect_future_world_teacher import sampled_future, worlds


class TestFutureWorldTeacher(TestCase):
    def test_matched_dice_and_disjoint_worlds(self):
        plan=worlds(91,2,32)
        self.assertEqual([p[0] for p in plan[:8]],[p[0] for p in plan[8:16]])
        self.assertEqual(len({p[1] for p in plan[8:]}),16)
        self.assertFalse({p[0] for p in plan[:16]}&{p[0] for p in plan[16:]})
        self.assertFalse(set(plan)&set(worlds(91,3,32)))

    def test_resampling_changes_only_future_deck_order_and_rng(self):
        base=SimpleNamespace(deck=[0,0,1,2,2,3,4],rng=Random(80),
                             hands=[[1],[0]],discard_pile=[2],known_rolls=[8])
        left,right=deepcopy(base),deepcopy(base)
        right.deck.reverse()
        sampled_future(left,100);sampled_future(right,100)
        self.assertEqual(left.deck,right.deck)
        self.assertEqual(Counter(left.deck),Counter(base.deck))
        self.assertEqual(left.rng.getstate(),right.rng.getstate())
        self.assertNotEqual(left.rng.getstate(),base.rng.getstate())
        self.assertEqual((left.hands,left.discard_pile,left.known_rolls),
                         (base.hands,base.discard_pile,base.known_rolls))

    def test_disjoint_audit_halves_not_used_for_proposals(self):
        a=[[1]]*8+[[0]]*8+[[0]]*4+[[1]]*4
        b=[[0]]*8+[[1]]*8+[[1]]*4+[[0]]*4
        row=dict(seed=1,position=dict(actions=[
            dict(action=["city",[]],tapes=a),dict(action=["buy",[]],tapes=b)]))
        r=summarize([row])
        self.assertEqual(r["teacher_disagreements"],1)
        self.assertEqual(r["varied_vs_fixed"],[4,-4])
        self.assertEqual(r["fixed_vs_anchor"],[0,0])
