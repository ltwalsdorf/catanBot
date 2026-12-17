from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import training
from planning_episode_rank import INDEX, ZERO
from planning_paid_episode import PaidEpisodeRank, alternative_distribution
from simulator import Action


class PaidEpisodeTests(TestCase):
    def test_anchor_end_and_certificates_are_not_replaced(self):
        view=SimpleNamespace(seat=0,turn=11)
        bot=SimpleNamespace(last_certificate=(),last_winning_quote=())
        actor=PaidEpisodeRank(10,0,ZERO,True)
        with patch("planning_paid_episode.menu") as m:
            self.assertEqual(actor.select(bot,view,Action("end"),False),Action("end"))
            self.assertEqual(actor.select(bot,view,Action("buy"),True),Action("buy"))
            bot.last_certificate=(Action("buy"),)
            self.assertEqual(actor.select(bot,view,Action("buy"),False),Action("buy"))
            m.assert_not_called()

    def test_fixed_coin_and_no_end_replacements(self):
        anchor,road,bank,end=[Action(k) for k in ("buy","road","bank","end")]
        f=(0.,)*(max(INDEX)+1)
        g=(.5,)+f[1:]
        h=(-.5,)+f[1:]
        beta=(.35,)+ZERO[1:]
        self.assertEqual(alternative_distribution([ZERO,ZERO],ZERO),(.5,.5))
        bot=SimpleNamespace(last_certificate=(),last_winning_quote=())
        switched=0
        with patch("planning_paid_episode.menu",return_value=((anchor,f),(end,f),(road,g),(bank,h))):
            for seed in range(60):
                view=SimpleNamespace(seat=0,turn=12)
                base=PaidEpisodeRank(seed,0,ZERO,True)
                learned=PaidEpisodeRank(seed,0,beta,False)
                a=base.select(bot,view,anchor,False)
                b=learned.select(bot,view,anchor,False)
                self.assertNotEqual(a,end)
                self.assertNotEqual(b,end)
                self.assertEqual(a==anchor,b==anchor)
                if a==anchor:
                    self.assertEqual(tuple(base.g),ZERO)
                else:
                    switched+=1
                self.assertEqual(base.select(bot,view,anchor,False),anchor)
        self.assertGreater(switched,0)
        self.assertLess(switched,60)
