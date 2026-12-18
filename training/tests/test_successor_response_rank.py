import unittest
from unittest.mock import Mock, patch

import training
import train_successor_response_rank as t


class SuccessorResponseTest(unittest.TestCase):
    def test_coverage_requires_both_folds_and_regimes(self):
        rows=[dict(strict=s,prefix_probe=[False,True,False]) for s in (False,True)
              for _ in range(t.MIN_SUPPORTED)]
        self.assertTrue(t.ready(dict(fit=rows,hold=rows)))
        self.assertFalse(t.ready(dict(fit=rows,hold=rows[:-1])))

    def test_never_changes_an_action_on_the_next_turn(self):
        s=Mock()
        s.game.winner=None
        s.game.turn=60
        self.assertEqual(t.action_response(s,0,59),(None,None))
        s.decision.assert_not_called()

    def test_winner_never_invokes_policy(self):
        s=Mock()
        s.game.winner=0
        s.game.turn=60
        self.assertEqual(t.action_response(s,0,60),(None,None))
        s.decision.assert_not_called()

    def test_second_branch_replays_original_key_instead_of_copying_generator(self):
        sim=Mock()
        sim.game.turn=50
        r=dict(seed=10,seat=0,strict=False,position=dict(step=14,turn=50))
        moves=["a","b","c"]
        def clone(_,move,key):
            return (move,key,(i for i in range(2)))
        with patch.object(t,"exact",return_value=(sim,moves)), \
             patch.object(t,"clone_first",side_effect=clone) as copy, \
             patch.object(t,"action_response",return_value=("default","override")), \
             patch.object(t,"finish",side_effect=lambda _,seat,a: [int(a=="override"),52]):
            p=t.labels((r,2))["position"]
        self.assertEqual(copy.call_count,12)
        self.assertEqual(p["tails"]["response"],[[[1,52]]*3]*2)
        self.assertEqual(p["tails"]["default"],[[[0,52]]*3]*2)
        self.assertEqual(p["edited"],[[True]*3]*2)
