import unittest

from planning_cards import CardPlanningBot, Cards
from planning_synergy import SynergyPlanningBot
from planning_trade import TradePlanningBot, Trade
from planning_v2 import LearnedPlanningBot, PlanningParameters
from run import Bot, simulate


class CombinedPolicyTest(unittest.TestCase):
    def run_trace(self,bot):
        game,steps=simulate(40505,bots=[bot]+[Bot(110+i) for i in range(1,4)],resource_observers=True)
        self.assertIsNotNone(game.winner)
        return game.winner,steps

    def test_single_component_ablation_matches_original(self):
        base=PlanningParameters()
        cards=Cards(1.20595,.54716,.37241)
        trade=Trade(.63481,.43569,0)
        incumbent=LearnedPlanningBot(37,0,base)
        for card,exch,original in ((Cards(),Trade(),incumbent),
                (cards,Trade(),CardPlanningBot(37,0,base,cards)),
                (Cards(),trade,TradePlanningBot(37,0,base,trade))):
            mixed=SynergyPlanningBot(37,0,base,card,exch)
            self.assertEqual(self.run_trace(mixed),self.run_trace(original))

    def test_both_components_complete_same_seed_reproducibly(self):
        def generate():
            return self.run_trace(SynergyPlanningBot(37,0,PlanningParameters(),Cards(.8,.4,.3),Trade(.4,.8,0)))
        self.assertEqual(generate(),generate())
