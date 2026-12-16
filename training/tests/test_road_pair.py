from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_road_pair import RoadPairBot,configure,plan
from planning_winning_offer import WinningOfferBot
from simulator import Action,Game,available_road_sites,Event

SETTINGS=dict(best_site=2,depth_option=1,port_option=.5,road_race=1,hold=0)

class RoadPairTests(TestCase):
    def test_validate_config(self):
        self.assertEqual(configure(SETTINGS).hold,0)
        for data in ({**SETTINGS,"hold":True},{**SETTINGS,"best_site":-1},
                     {**SETTINGS,"road_race":float("inf")}):
            with self.assertRaises(ValueError):configure(data)

    def test_all_proposals_on_actual_engine_and_respect_piece_cap(self):
        for i in range(12):
            g=Game(11867000+i)
            r=Random(77+i)
            while g.phase.startswith("setup"):
                g.step(r.choice(g.legal_actions()))
            while g.phase!="main":
                if g.phase=="roll":
                    g.dice=iter([8])
                    g.step(Action("roll"))
                else:g.step(r.choice(g.legal_actions()))
            g.free_roads=2;g.resume_phase="main";g.phase="free_road"
            v=g.view();s=v.seat
            bot=SimpleNamespace(road_pair=configure(SETTINGS),site_value=lambda v,i:1+(i%7))
            firsts=[a.args[0] for a in v.actions if a.kind=="road"]
            seqs=plan(bot,v,firsts,2)
            self.assertEqual(len(seqs),len(firsts))
            self.assertTrue(any(len(seq)==2 for _,seq in seqs))
            import copy
            for _,seq in seqs:
                b=copy.deepcopy(g)
                for e in seq:
                    self.assertEqual(b.actor,s)
                    self.assertEqual(b.phase,"free_road")
                    b.step(Action("road",(e,)))
                    b.check_invariants()
                self.assertEqual(b.phase,"main")
            near=list(v.roads)
            free=set(firsts)
            fixed=[i for i,o in enumerate(near) if o is None and i not in free]
            for e in fixed[:14-near.count(s)]:near[e]=s
            self.assertEqual(near.count(s),14)
            from dataclasses import replace
            w=replace(v,roads=tuple(near))
            f=available_road_sites(w.buildings,w.roads,s)
            self.assertTrue(f)
            self.assertTrue(all(len(seq)==1 for _,seq in plan(bot,w,f,2)))

    def test_observes_remaining_placements(self):
        bot=object.__new__(RoadPairBot)
        v=SimpleNamespace(seat=1,events=(Event("development",(1,"roads")),))
        with patch.object(WinningOfferBot,"observe"):
            bot.observe(v)
            self.assertEqual(bot.free_remaining,2)
            v.events=(Event("build",(1,"road",3,(0,)*5)),)
            bot.observe(v)
            self.assertEqual(bot.free_remaining,1)
            v.events=(Event("turn",(2,)),)
            bot.observe(v)
            self.assertEqual(bot.free_remaining,0)
