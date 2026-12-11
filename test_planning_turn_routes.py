import unittest
from dataclasses import replace
from board import INCIDENT,NEIGHBORS
from planning_turn_routes import FEATURES,policy,read_route,routes
from simulator import Action,Game,bundle
from test_planning_bank_conversion import bank_position
from test_planning_trade_defense import RELEASE


def candidate(learn=True):
    cfg=RELEASE|{"architecture":"planning-turn-routes-v1",
                 "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
                 "turn_routes":{"weights":[float(learn)]+[0.]*(len(FEATURES)-1),"floor":.05}}
    b=policy(11,0,cfg)
    b.tracker=None
    return b


def road_position(triple=False):
    g=Game(81);g.phase="main"
    start=0
    near=NEIGHBORS[start][0]
    g.buildings[start]=(0,1)
    g.roads[next(e for e in INCIDENT[start] if e in INCIDENT[near])]=0
    if triple:
        g.board=replace(g.board,ports=((start,near,4),))
        g.transfer(None,0,bundle([0,1,1,2,3,4,4]))
    else:
        g.transfer(None,0,bundle([0,0,1,1,2,3]))
    return g


class TurnRouteTest(unittest.TestCase):
    def test_bank_route_finishes_city_at_nine(self):
        for rate in (2,3,4):
            g=bank_position(rate);b=candidate(False)
            self.assertEqual(b.choose(g.view()),Action("bank",(0,4)))
            g.step(Action("bank",(0,4)))
            a=b.choose(g.view())
            self.assertEqual(a.kind,"city")
            g.step(a)
            self.assertEqual(g.winner,0)

    def test_already_legal_winning_city_beats_route(self):
        g=bank_position(2);g.transfer(None,0,bundle([4]))
        self.assertEqual(routes(g.view()),[])
        self.assertEqual(candidate().choose(g.view()).kind,"city")

    def test_road_then_settlement_changes_legal_locations(self):
        g=road_position();b=candidate()
        self.assertFalse(any(a.kind=="settlement" for a in g.legal_actions()))
        a=b.choose(g.view())
        self.assertEqual(a.kind,"road")
        g.step(a)
        a=b.choose(g.view())
        self.assertEqual(a.kind,"settlement")
        self.assertIn(a,g.legal_actions())
        g.step(a)
        self.assertEqual(g.score(0),2)

    def test_bank_road_settlement_complete_actions_in_same_turn(self):
        g=road_position(True);b=candidate()
        self.assertTrue(any(len(r[0])==3 for r in routes(g.view())))
        for expected in ("bank","road","settlement"):
            a=b.choose(g.view())
            self.assertEqual(a.kind,expected)
            self.assertIn(a,g.legal_actions())
            g.step(a)
        self.assertEqual(g.score(0),2)
        self.assertEqual(g.turn,0)

    def test_hidden_offer_and_non_main_disable_routes(self):
        g=road_position()
        g.transfer(None,1,bundle([4]))
        g.step(Action("offer",(1,bundle([0]),bundle([4]))))
        self.assertFalse(routes(g.view()))
        g=road_position();g.phase="roll"
        self.assertFalse(routes(g.view()))

    def test_incomplete_route_not_followed_on_other_turn(self):
        g=road_position();b=candidate()
        a=b.choose(g.view());g.step(a)
        v=g.view()
        self.assertIsNotNone(b.route)
        b.choose(replace(v,phase="roll",turn=4,actions=(Action("roll"),)))
        self.assertIsNone(b.route)

    def test_reject_bad_checkpoint(self):
        with self.assertRaises(ValueError):read_route({"weights":[],"floor":.1})

if __name__=="__main__":unittest.main()
