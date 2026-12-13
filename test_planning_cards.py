import unittest
from dataclasses import replace

from planning_cards import CardPlanningBot, Cards, read_cards
from planning_v2 import LearnedPlanningBot, PlanningParameters
from run import Bot, simulate
from simulator import Action, Game, bundle


class CardPolicyTest(unittest.TestCase):
    def test_zero_weights_reproduce_incumbent(self):
        def run(bot):
            return simulate(316,bots=[bot]+[Bot(110+i) for i in range(1,4)],
                            resource_observers=True)
        p=PlanningParameters()
        ga,a=run(LearnedPlanningBot(5,0,p))
        gb,b=run(CardPlanningBot(5,0,p,Cards()))
        self.assertEqual(a,b)
        self.assertEqual(ga.winner,gb.winner)

    def test_plenty_finishes_city_even_before_roll(self):
        game=Game(37)
        v=game.view()
        buildings=list(v.buildings)
        buildings[0]=(0,1)
        v=replace(v,buildings=tuple(buildings),scores=(9,6,7,7),phase="roll",
                  hand=bundle([4,4,3]))
        action=Action("plenty",bundle([4,3]))
        bot=CardPlanningBot(5,0,PlanningParameters(),Cards(plenty=1))
        self.assertEqual(bot.score(v,action),900)
        self.assertLess(bot.score(replace(v,scores=(6,6,7,7)),action),0)

    def test_monopoly_distinguishes_final_point_from_raw_count(self):
        game=Game(37)
        v=game.view()
        buildings=list(v.buildings)
        buildings[0]=(0,1)
        v=replace(v,buildings=tuple(buildings),scores=(9,6,7,7),phase="main",
                  hand=bundle([4,4,3,3]),bank=(14,19,19,17,16))
        bot=CardPlanningBot(5,0,PlanningParameters(),Cards(monopoly=1))
        self.assertGreater(bot.score(v,Action("monopoly",(4,))),bot.score(v,Action("monopoly",(0,))))

    def test_weight_validation(self):
        for w in (float("inf"),-1,True):
            with self.assertRaises(ValueError): read_cards({"monopoly":w,"knight":0,"plenty":0})
