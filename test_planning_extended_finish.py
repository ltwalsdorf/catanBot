import unittest
from planning_certified_finish import initial,score
from planning_extended_finish import Node,certificate,policy,read_ext,step
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE


def card(g,kind):
    g.players[0].development.append((kind,0))
    g.deck.remove(kind)


def road_fixture(length):
    g=Game(8575330);g.phase="main";g.turn=4
    for e in (5,12,7,6,8)[:length]:g.roads[e]=0
    for v in (5,9,11,12):g.buildings[v]=(0,2)
    card(g,"roads")
    return g


def replay(test,g,proof):
    test.assertIsNone(g.winner)
    for a in proof:
        g.validate(a);g.step(a);g.check_invariants()
    test.assertEqual(g.winner,0)


class ExtendedFinishTests(unittest.TestCase):
    def test_road_card_wins_after_first_free_road(self):
        g=road_fixture(4)
        self.assertEqual(g.longest_road(0),4)
        self.assertEqual(certificate(g.view(),4,False,False,420),())
        line=certificate(g.view(),4,True,True,620)
        self.assertEqual([a.kind for a in line],["roads","road"])
        replay(self,g,line)

    def test_road_card_can_use_two_free_roads_and_preserves_hand(self):
        g=road_fixture(3)
        v=g.view()
        line=certificate(v,4,True,True,620)
        self.assertEqual([a.kind for a in line],["roads","road","road"])
        cfg=RELEASE|{"architecture":"planning-extended-finish-v1",
                     "extended_finish":{"depth":4,"road_card":True,"late_cards":True,"budget":620}}
        bot=policy(42,0,cfg)
        for a in line:
            self.assertEqual(bot.choose(g.view()),a)
            g.validate(a);g.step(a)
        self.assertEqual(g.winner,0)
        self.assertEqual(tuple(g.players[0].cards),v.hand)
        self.assertEqual(tuple(g.bank),v.bank)

    def test_free_phase_ends_when_only_one_road_piece_remains(self):
        g=Game(34);g.phase="main";g.turn=4
        for i in range(14):g.roads[i]=0
        card(g,"roads")
        root=Node(initial(g.view()),("roads",))
        around=step(root,0,g.board,Action("roads"));g.step(Action("roads"))
        a=next(a for a in g.legal_actions() if a.kind=="road")
        after=step(around,0,g.board,a);g.step(a);g.check_invariants()
        self.assertEqual(g.phase,"main")
        self.assertEqual(after.free,0)
        self.assertEqual(after.board_state.roads,tuple(g.roads))
        self.assertEqual(score(after.board_state,0),g.score(0,True))

    def test_cannot_play_a_new_or_used_development_card(self):
        g=road_fixture(4);g.players[0].development=[("roads",g.turn)]
        self.assertNotIn(Action("roads"),g.view().actions)
        self.assertEqual(certificate(g.view(),4,True,True,620),())
        g.players[0].development=[("roads",0)];g.played=True
        self.assertEqual(certificate(g.view(),4,True,True,620),())

    def test_plenty_after_ordinary_moves_uses_updated_bank_and_is_single_use(self):
        g=Game(34);g.phase="main";g.turn=4
        g.buildings[4]=(0,1)
        g.transfer(None,0,bundle([3,3,4,4,4]))
        card(g,"plenty")
        v=g.view();root=Node(initial(v),("plenty",))
        city=Action("city",(4,))
        k=step(root,0,g.board,city);g.step(city)
        from planning_extended_finish import actions
        self.assertEqual(set(a for a in actions(k,0,g.board,True) if a.kind=="plenty"),
                         set(a for a in g.legal_actions() if a.kind=="plenty"))
        a=next(a for a in g.legal_actions() if a.kind=="plenty")
        child=step(k,0,g.board,a);g.step(a)
        self.assertEqual(child.dev,())
        self.assertEqual(child.board_state.hand,tuple(g.players[0].cards))
        self.assertEqual(child.board_state.bank,tuple(g.bank))

    def test_bank_trade_changes_plenty_from_one_card_to_two(self):
        from planning_extended_finish import actions
        g=Game(318);g.phase="main";g.turn=4
        g.transfer(None,0,bundle([0]*4))
        g.transfer(None,1,(15,19,19,18,19))
        card(g,"plenty")
        initial_plenty=[a for a in g.legal_actions() if a.kind=="plenty"]
        self.assertEqual(initial_plenty,[Action("plenty",bundle([3]))])
        a=Action("bank",(0,3))
        projected=step(Node(initial(g.view()),("plenty",)),0,g.board,a)
        g.step(a)
        want=Action("plenty",bundle([0,0]))
        self.assertEqual([a for a in actions(projected,0,g.board,True) if a.kind=="plenty"],[want])
        self.assertEqual([a for a in g.legal_actions() if a.kind=="plenty"],[want])
        self.assertNotIn(initial_plenty[0],g.legal_actions())

    def test_bool_budget_is_rejected(self):
        with self.assertRaises(ValueError):read_ext({"depth":4,"road_card":True,"late_cards":True,"budget":False})


if __name__=="__main__":unittest.main()
