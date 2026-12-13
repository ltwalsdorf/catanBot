from dataclasses import replace
import unittest
from board import EDGES
from simulator import Action,Game
from planning_road_tempo import FEATURES,length,one,road_distance,options,policy,target
from test_planning_opening_tempo import cfg

class RoadTempoTests(unittest.TestCase):
    def test_length_threshold_holds_tie_only_for_incumbent(self):
        self.assertEqual(target((5,5,3,2),0,0),5)
        self.assertEqual(target((5,5,3,2),0,1),6)
        self.assertIsNone(Game.award((5,5,3,2),5,None))

    def test_two_edge_forecast_is_a_replayable_board_path(self):
        for seed in range(9035000,9035008):
            g=Game(seed)
            for _ in range(16):g.step(g.legal_actions()[0])
            b,r=tuple(g.buildings),tuple(g.roads)
            p=0;now=length(b,r,p)
            seen={now}
            for k,e in one(b,r,p):
                next_r=r[:e]+(p,)+r[e+1:]
                seen.add(k)
                seen.update(z for z,_ in one(b,next_r,p))
            for goal in range(now,now+5):
                answer=road_distance(b,r,p,goal)
                if answer!=3:self.assertGreaterEqual(max(seen),goal)

    def test_queued_action_will_not_be_replaced(self):
        c=cfg()
        c.update(architecture="planning-road-tempo-v1",
                 road_tempo={"early_weights":[0.]*len(FEATURES),"win_weights":[0.]*len(FEATURES),
                             "mix":.5,"floor":0.,"close":2.8,"stage":"all"})
        g=Game(9035000)
        for _ in range(16):g.step(g.legal_actions()[0])
        v=replace(g.view(),phase="main",scores=(7,3,4,4),actions=(Action("end"),))
        b=policy(12,0,c)
        b.cert_turn=v.turn;b.cert_queue=(v.actions[0],)
        self.assertEqual(b.choose(v),v.actions[0])
        self.assertFalse(b.last_road_override)
