from math import log
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import training
from planning_episode_rank import EpisodeRank, INDEX, PRIOR_SWITCH, ZERO, choose_index, distribution, statistics
from simulator import Action


class EpisodeRankTests(TestCase):
    def test_categorical_gradient_matches_log_likelihood(self):
        x=[ZERO,(.5,)+(0.,)*(len(INDEX)-1),(-.25,)+(0.,)*(len(INDEX)-1)]
        p=distribution(x,ZERO)
        self.assertAlmostEqual(p[0],1-PRIOR_SWITCH)
        self.assertAlmostEqual(sum(p),1.)
        for i in range(3):
            grad,variance=statistics(x,p,i)
            h=1e-6
            p2=distribution(x,(h,)+ZERO[1:])
            self.assertAlmostEqual((log(p2[i])-log(p[i]))/h,grad[0],places=6)
            self.assertGreater(variance[0],0.)
        self.assertEqual(choose_index(p,.9999),2)

    def test_locked_proofs_and_second_choice_same_turn_keep_anchor(self):
        k=Action("end");b=Action("buy")
        view=SimpleNamespace(seat=2,turn=41)
        bot=SimpleNamespace(last_certificate=(),last_winning_quote=())
        features=(0.,)*(max(INDEX)+1)
        actor=EpisodeRank(132,2,ZERO,True)
        with patch("planning_episode_rank.menu",return_value=((k,features),(b,features))) as m:
            self.assertEqual(actor.select(bot,view,k,True),k)
            bot.last_winning_quote=(b,)
            self.assertEqual(actor.select(bot,view,k,False),k)
            bot.last_winning_quote=()
            self.assertIn(actor.select(bot,view,k,False),(b,k))
            self.assertEqual(actor.select(bot,view,k,False),k)
            self.assertEqual(actor.eligible,1)
            m.assert_called_once()
