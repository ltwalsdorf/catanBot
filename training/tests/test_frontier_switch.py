from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
from pathlib import Path
from simulator import Action,Game
from planning_frontier_switch import settings,signal,frontiers,policy,ARCH

class FrontierSwitchTests(TestCase):
    def test_fit_parameter_bounds(self):
        self.assertEqual(settings({"contested":True,"weight":1.2}),(True,1.2))
        for bad in (-1,3.1,True,float("nan")):
            with self.assertRaises(ValueError):
                settings({"contested":False,"weight":bad})

    def test_contested_access_and_own_ready_site_change_the_signal(self):
        v=SimpleNamespace(seat=0, buildings=(None,)*4, roads=(None,),
                          board=SimpleNamespace(numbers=(6,8,5)))
        p=lambda direct,near:(frozenset(direct),frozenset(near))
        with (patch("planning_frontier_switch.TOUCHES",((0,1,2),)*4),
              patch("planning_frontier_switch.frontiers",side_effect=[p((),(1,)),p((1,),()),p((),()),p((),()),p((),(1,)),p((2,),(1,))])):
            high_risk=signal(v,True)
            clear=signal(v,False)
            already_ready=signal(v,False)
        self.assertLess(high_risk,clear)
        self.assertLess(already_ready,clear)

    def test_graph_openness_matches_actual_road_legality_positive_case(self):
        g=Game(3); g.buildings[0]=(0,1)
        direct,near=frontiers(tuple(g.buildings),tuple(g.roads),0)
        self.assertEqual(direct,frozenset())
        self.assertEqual(near,frozenset()) # adjacent vertices fail distance rule

    def test_protect_unsupported_choices_and_certificates(self):
        champ=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        c={**champ,"architecture":ARCH,"frontier_switch":{"contested":True,"weight":2.6}}
        bot=policy(123,0,c)
        buy=Action("buy")
        road=Action("road",(0,))
        v=SimpleNamespace(seat=0,phase="main",offer=None,scores=(4,3,4,3),
                          actions=(road,buy),road_award=0,roads=(None,),buildings=())
        with (patch("planning_frontier_switch.WinningOfferBot.choose",return_value=buy),
              patch.object(bot,"score",side_effect=lambda v,a,l:2.0),
              patch("planning_frontier_switch.longest_road",return_value=2),
              patch("planning_frontier_switch.signal",return_value=.8)):
            bot.last_certificate=()
            bot.last_winning_quote=()
            self.assertEqual(bot.choose(v),road)
            self.assertEqual(bot.edits,1)
            bot.cert_queue=(buy,)
            self.assertEqual(bot.choose(v),buy)
            bot.cert_queue=()
            v.actions=(buy,)
            self.assertEqual(bot.choose(v),buy)
            v.actions=(buy,road)
            v.scores=(4,3,4,9)
            self.assertEqual(bot.choose(v),buy)
