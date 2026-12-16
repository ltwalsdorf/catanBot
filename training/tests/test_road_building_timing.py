from types import SimpleNamespace
from unittest import TestCase

from run import Simulation
from simulator import Action
from survey_road_building_timing import CARD, advance_card, classify, describe, frontier


class RoadBuildingTimingTest(TestCase):
    def test_free_roads_do_not_spend_cards_and_open_a_site(self):
        def grow(v):
            def opened(a):
                i,=a.args
                roads=v.roads[:i]+(v.seat,)+v.roads[i+1:]
                return len(frontier(v.buildings,roads,v.seat))
            return max(v.actions,key=opened)
        b=SimpleNamespace(choose=grow)
        s=Simulation(667,[b,None,None,None]);g=s.game
        g.turn=8;g.active=0;g.phase="main"
        g.buildings[0]=(0,1)
        g.players[0].development=[("roads",0)]
        g.transfer(None,0,(1,1,1,1,0))
        v=g.view()
        self.assertIn(CARD,v.actions)
        self.assertFalse(frontier(v.buildings,v.roads,0))
        trial=classify(s,v)
        self.assertEqual(trial["cohort"],"funded_new_site")
        self.assertEqual(len(trial["free_edges"]),2)
        self.assertIn(CARD,g.legal_actions())
        self.assertEqual(len(advance_card(s)),2)
        self.assertEqual(g.players[0].cards,[1,1,1,1,0])
        self.assertEqual(g.roads.count(0),2)
        self.assertEqual(g.phase,"main")
        self.assertNotIn(CARD,g.legal_actions())
        for event in (x for x in g.events if x.kind=="build"):
            self.assertFalse(any(event.data[-1]))

    def test_paired_effect_direction_accounts_for_actual_baseline(self):
        p=dict(won=1,builds=2,roads=0,road_holder=True,proof_allowed=False)
        h=dict(won=0,builds=1,roads=1,road_holder=False,proof_allowed=False)
        def row(baseline):
            return dict(seed=7,strict=False,case=dict(cohort="future_site",baseline=baseline,
                flips_award=False,tapes=[[3,p,h],[4,p,h]]))
        q=describe([row("hold"),row("hold"),row("now")])
        self.assertEqual(q["future_site:hold"]["gain"],1)
        self.assertEqual(q["future_site:hold"]["boards"],1)
        self.assertEqual(q["future_site:hold"]["cases"],2)
        self.assertEqual(q["future_site:now"]["gain"],-1)
