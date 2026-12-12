import unittest
from copy import deepcopy
from planning_certified_finish import advance,certificate,initial,policy,read_finish,score,steps
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE

def road_cut():
    g=Game(8545700);g.phase="main"
    for e in (1,0,2,3,4,9):g.roads[e]=1
    for e in (5,12,7,6,8):g.roads[e]=0
    for v,k in ((5,2),(9,2),(11,2),(12,1)):g.buildings[v]=(0,k)
    g.road_award=1
    g.transfer(None,0,bundle([0,1,2,3,3,3,4,4,4]))
    return g


def assert_won(test,g,line):
    test.assertTrue(line)
    for a in line:
        test.assertIsNone(g.winner)
        g.validate(a);g.step(a);g.check_invariants()
    test.assertEqual(g.winner,0)


class CertifiedFinishTest(unittest.TestCase):
    def test_seven_to_ten_is_legal_and_cuts_a_six_road_holder(self):
        g=road_cut();v=g.view()
        self.assertEqual(v.scores[0],7)
        self.assertEqual([g.longest_road(p) for p in (0,1)],[5,6])
        line=certificate(v,1,False)
        self.assertEqual(line,(Action("settlement",(3,)),))
        assert_won(self,g,line)
        self.assertEqual(g.road_award,0)

    def test_bank_sees_real_port_cost_and_empty_bank(self):
        g=road_cut();g.phase="main";g.turn=4
        # Disable the one-road-cut option but give 9 visible points and a legal city upgrade.
        g.roads=[None]*len(g.roads)
        g.road_award=None;g.army_award=0
        old=tuple(g.players[0].cards);g.transfer(0,None,old)
        g.transfer(None,0,bundle([0,0,0,0,3,3,4,4]))
        v=g.view()
        self.assertEqual(v.scores[0],9)
        line=certificate(v,2,False)
        self.assertEqual([a.kind for a in line],["bank","city"])
        self.assertEqual(line[0].args[1],4)
        model=policy(91,0,RELEASE|{"architecture":"planning-certified-finish-v1",
                     "certified_finish":{"depth":2,"dev":False,"budget":220}})
        for x in line:
            self.assertEqual(model.choose(g.view()),x);g.step(x)
        self.assertEqual(g.winner,0)
        g=road_cut()
        g.roads=[None]*len(g.roads);g.road_award=None;g.army_award=0
        g.transfer(0,None,tuple(g.players[0].cards))
        g.transfer(None,0,bundle([0,0,0,0,3,3,4,4]))
        g.transfer(None,1,bundle([4]*17))
        self.assertEqual(certificate(g.view(),2,False),())

    def test_monopoly_total_is_public_and_does_not_depend_on_rival_identity(self):
        g=road_cut();g.roads=[None]*len(g.roads);g.road_award=None;g.army_award=0;g.turn=4
        g.transfer(0,None,tuple(g.players[0].cards))
        g.transfer(None,0,bundle([3,3]))
        g.transfer(None,1,bundle([4,4,4]))
        g.players[0].development.append(("monopoly",0));g.deck.remove("monopoly")
        a=certificate(g.view(),2,True)
        self.assertEqual([s.kind for s in a],["monopoly","city"])
        alt=deepcopy(g);alt.transfer(1,2,bundle([4,4,4]))
        self.assertEqual(certificate(alt.view(),2,True),a)
        assert_won(self,g,a)

    def test_pre_roll_knight_proof_and_no_nonknight_preroll_card(self):
        g=road_cut();g.roads=[None]*len(g.roads);g.road_award=None;g.army_award=None
        g.buildings[14]=(0,1);g.phase="roll";g.turn=4
        g.players[0].knights=2
        for k in ("knight","plenty"):
            g.players[0].development.append((k,0));g.deck.remove(k)
        self.assertEqual(certificate(g.view(),3,False),())
        line=certificate(g.view(),3,True)
        self.assertEqual(line,(Action("knight"),))
        g.step(line[0]);self.assertEqual(g.winner,0)

    def test_shadow_engine_actions_and_state_agree(self):
        g=road_cut()
        for a in steps(initial(g.view()),0,g.board):
            actual=deepcopy(g);actual.validate(a);actual.step(a)
            shadow=advance(initial(g.view()),0,g.board,a)
            self.assertEqual((shadow.buildings,shadow.roads,shadow.hand,shadow.bank,score(shadow,0),shadow.road_holder),
                             (tuple(actual.buildings),tuple(actual.roads),tuple(actual.players[0].cards),tuple(actual.bank),actual.score(0,True),actual.road_award))

    def test_settings_type_validation(self):
        with self.assertRaises(ValueError):read_finish({"depth":True,"dev":True,"budget":220})


if __name__=="__main__":unittest.main()
