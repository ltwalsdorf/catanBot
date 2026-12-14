from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_robber_duration import DurationBot
from planning_robber_gate import RobberGateBot,FEATURES,settings
from train_robber_gate import stats
from simulator import Action

class RobberGateTests(TestCase):
    def test_only_lets_approved_proposal_through(self):
        bot=RobberGateBot.__new__(RobberGateBot)
        old=Action("robber",(1,2));new=Action("robber",(3,2))
        bot.duration_info=(old,new,2.0,2.3)
        v=SimpleNamespace()
        with patch.object(DurationBot,"choose",return_value=new),patch("planning_robber_gate.vector",
                return_value=(1.,)+(0.,)*(len(FEATURES)-1)):
            for coeff,wanted in ((.1,new),(.01,old),(.025,old),(-.07,old)):
                bot.gate=((coeff,)+(0.,)*(len(FEATURES)-1),.025)
                self.assertEqual(bot.choose(v),wanted)

    def test_protected_base_action_not_reconsidered(self):
        bot=RobberGateBot.__new__(RobberGateBot);bot.duration_info=None
        move=Action("confirm")
        with patch.object(DurationBot,"choose",return_value=move),patch("planning_robber_gate.vector") as f:
            self.assertEqual(bot.choose(None),move);f.assert_not_called()

    def test_bounded_checkpoint(self):
        for w,f in (([0.]*(len(FEATURES)-1),.025),([0.]*len(FEATURES),float("nan")),
                    ([float("inf")]*len(FEATURES),.1)):
            with self.assertRaises(ValueError):settings(dict(weights=w,floor=f))

    def test_held_nets_keep_replicates_separate(self):
        r=dict(seat=0,order=1,features=[1.]*len(FEATURES),
               results=[[1,[1,0,1],[0,0,1]],[2,[0,0,1],[1,0,1]]])
        self.assertEqual(stats([r],None)["selected_nets"],[-1,1])
        self.assertEqual(stats([r],[0.]*len(FEATURES))["selected"],0)
