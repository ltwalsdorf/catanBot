from random import Random
from types import SimpleNamespace
from unittest import TestCase

import training
from board import Board
from planning_opening_episode import OpeningEpisodeRank, ZERO, BASE, candidate_rows
from simulator import Action


class OpeningEpisodeTests(TestCase):
    def test_public_menu_and_one_assigned_placement(self):
        board=Board.generate(Random(35))
        actions=tuple(Action("settlement",(i,)) for i in (0,4,12,14,18))
        view=SimpleNamespace(board=board, buildings=[None]*54,
                             actions=actions,seat=1,phase="setup_settlement")
        bot=SimpleNamespace(score=lambda v,a:a.args[0]/10,
                            last_certificate=(),last_winning_quote=())
        anchor=actions[3]
        rows=candidate_rows(bot,view,anchor)
        self.assertEqual(len(rows),3)
        self.assertTrue(all(a in actions and a!=anchor and not any(x[len(BASE):]) for a,x in rows))
        actor=OpeningEpisodeRank(52,1,ZERO,True,"first")
        self.assertEqual(actor.select(bot,view,anchor,True),anchor)
        self.assertIn(actor.select(bot,view,anchor,False),actions)
        self.assertEqual(actor.select(bot,view,anchor,False),anchor)
        self.assertEqual(actor.eligible,1)
        other=OpeningEpisodeRank(52,1,ZERO,True,"return")
        self.assertEqual(other.select(bot,view,anchor,False),anchor)
        self.assertEqual(other.eligible,0)
