import json
from pathlib import Path
from unittest import TestCase

from board import EDGES,NEIGHBORS,POINTS
from planning_sequence_reserve import ARCH,projects,policy,sum_cost,income
from simulator import Game,ZERO


class SequenceReserveTest(TestCase):
    def test_city_releases_a_settlement_piece(self):
        g=Game(331)
        b=g.buildings;p=0
        end=EDGES[0][0]
        g.roads[0]=p
        forbidden={end,*NEIGHBORS[end]}
        for i in range(len(POINTS)):
            if i in forbidden:continue
            b[i]=(p,1);forbidden.update((i,*NEIGHBORS[i]))
            if b.count((p,1))==5:break
        self.assertEqual(b.count((p,1)),5)
        static=projects(tuple(b),tuple(g.roads),p,1)[1]
        live=projects(tuple(b),tuple(g.roads),p,2)[1]
        x=(sum_cost("city","settlement"),2)
        self.assertNotIn(x,static)
        self.assertIn(x,live)

    def test_new_road_must_open_a_site_and_charge_both_bills(self):
        g=Game(13)
        p=0
        g.buildings[EDGES[0][0]]=(p,1)
        b,r=tuple(g.buildings),tuple(g.roads)
        x=(sum_cost("road","settlement"),1)
        self.assertEqual(x[0],(2,2,1,1,0))
        self.assertNotIn(x,projects(b,r,p,1)[1])
        self.assertNotIn(x,projects(b,r,p,2)[1]) # No direct site in one edge, distance rule.
        g.roads[0]=p
        self.assertIn(x,projects(b,tuple(g.roads),p,2)[1])

    def test_project_roll_cap_preserves_more_than_single_recipe(self):
        hist=((ZERO,30),((0,0,0,0,2),6))
        d=dict(income(hist,(0,0,0,0,6)))
        self.assertAlmostEqual(sum(d.values()),1.)
        self.assertGreater(d[(0,0,0,0,6)],0.)
        self.assertNotIn((0,0,0,0,3),d)

    def test_constructed_policy_keeps_original_weights(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        c.update(architecture=ARCH,sequence_reserve=dict(mode=2,gain=2.4))
        g=Game(420)
        b=policy(167,0,c)
        self.assertIsInstance(b.weights.production,float)
        self.assertIn(b.choose(g.view()),g.legal_actions())
