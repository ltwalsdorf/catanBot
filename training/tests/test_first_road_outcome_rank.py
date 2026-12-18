import unittest
from unittest.mock import Mock, patch
import training
import train_first_road_outcome_rank as t
import screen_first_road_outcome_rank as screen
from simulator import Action


class FirstRoadOutcomeRankTest(unittest.TestCase):
    def sample(self):
        return dict(actions=[dict(x=[0.],targets=[]),dict(x=[1.],targets=[2])],
                    y=[[[1,None,60],[1,18,60]]],strict=False,seed=4,ids=[0,1],picks={})

    def test_port_signal_cannot_change_terminal_only_fit(self):
        row=self.sample()
        m=t.fit([row],0.)
        self.assertEqual(t.selects(row["actions"],{"test":m}),{"test":0})
        row["y"][0][1][1]=None
        self.assertEqual(t.fit([row],0.),m)

    def test_equal_terminal_joint_can_learn_earlier_paid_port(self):
        row=self.sample()
        m=t.fit([row],.25)
        self.assertGreater(m["weights"][0],0.)
        self.assertEqual(t.selects(row["actions"],{"test":m}),{"test":1})

    def test_held_counts_port_and_win_separately(self):
        row=self.sample()
        row["picks"]["joint"]=1
        d=t.report([row],{"joint":{}})["false"]["metrics"]
        self.assertEqual(d["incumbent"]["early_paid_port"],0)
        self.assertEqual(d["joint"]["early_paid_port"],1)
        self.assertEqual(d["joint"]["terminal"],d["incumbent"]["terminal"])

    def test_screen_never_alters_non_first_or_locked_road(self):
        anchor=Action("road",(0,))
        bot=Mock(choose=Mock(return_value=anchor),cert_queue=(),last_certificate=(),last_winning_quote=())
        w=screen.TerminalRoad(bot)
        with patch.object(screen,"first_road",return_value=False),patch.object(screen,"selects") as select:
            self.assertIs(w.choose(Mock()),anchor)
            select.assert_not_called()
        bot.cert_queue=[anchor]
        with patch.object(screen,"first_road",return_value=True),patch.object(screen,"selects") as select:
            self.assertIs(w.choose(Mock()),anchor)
            select.assert_not_called()
        self.assertEqual(w.edits,0)
