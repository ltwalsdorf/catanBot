import unittest
from dataclasses import asdict

from planning_counteroffer import Counteroffer
from planning_trade_defense import TradeDefense
from planning_trade_premium import TradePremium
from planning_v2 import PlanningParameters
from train_trade_weights import KEYS, config, initial, resample, weights


class TradeWeightTests(unittest.TestCase):
    def setUp(self):
        self.base={"parameters":asdict(PlanningParameters()),"counteroffer":asdict(Counteroffer(2,.3,.1,0)),
                   "trade_premium":asdict(TradePremium(1.08,.34,2.3,.9,1.58)),
                   "trade_defense":asdict(TradeDefense(14,0,0,0,0)),
                   "winning_offer":{"max_pay":3,"min_close":.12},"commit_finish":{"budget":670}}

    def test_configuration_changes_only_trainable_fields(self):
        adjusted=config(self.base,{k:.4 for k in KEYS})
        self.assertEqual(set(adjusted),set(self.base))
        self.assertNotEqual(weights(adjusted),weights(self.base))
        for group,v in self.base.items():
            for k,original in v.items():
                if group+":"+k not in KEYS:
                    self.assertEqual(adjusted[group][k],original)
        self.assertLessEqual(adjusted["trade_defense"]["loss"],15)

    def test_trade_sampling_is_fixed_and_two_elites_are_retested(self):
        pop=initial(self.base)
        self.assertEqual(pop,initial(self.base))
        self.assertEqual(len(pop),12)
        for g,n in ((1,10),(2,7)):
            new,distribution=resample(g,self.base,pop)
            self.assertEqual(len(new),n)
            self.assertEqual(new[:2],pop[:2])
            self.assertEqual(set(distribution["log_means"]),KEYS)
            pop=new
