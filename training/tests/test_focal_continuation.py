"""Continuation changes weights only, not the actors or their observations."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import training
from diagnose_focal_continuation import followup,rollout


class FocalContinuationTests(unittest.TestCase):
    def test_only_focal_weights_are_swapped(self):
        bot=SimpleNamespace(policy="robust",weights=(1,),seen=[3],cert_queue=())
        note=bot.seen
        sim=SimpleNamespace(bots=[None,bot,None,None],observers=[note])
        followup(sim,1,SimpleNamespace(policy="offer",weights=(2,)))
        self.assertIs(sim.bots[1],bot)
        self.assertIs(sim.observers[0],note)
        self.assertEqual((bot.policy,bot.weights),("offer",(2,)))
        followup(sim,1,None)
        self.assertEqual(bot.policy,"offer")

    def test_first_move_resolves_before_switch(self):
        class Game:
            winner=None
            turn=1
        s=SimpleNamespace(game=Game())
        def inject(sim,action,seat,cutoff,counts):
            self.assertEqual(action,"first")
            sim.game.winner=seat
        with patch("diagnose_focal_continuation.inject",side_effect=inject), patch(
                "diagnose_focal_continuation.sampled_future"), patch(
                "diagnose_focal_continuation.followup") as f:
            self.assertEqual(rollout(s,{},"first",1,object(),13),[1,0,0,0,0])
            f.assert_not_called()


if __name__=="__main__":
    unittest.main()
