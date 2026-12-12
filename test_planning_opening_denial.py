import unittest
from board import TOUCHES
from planning_opening_denial import (FEATURES,launch_cards,options,picked_sites,policy,
                                     project_draft,read_denial,stats)
from planning_snake import board_features,read_snake
from simulator import Action,Game,SETUP
from test_planning_trade_defense import RELEASE


def position(seed,picks):
    game=Game(seed)
    for _ in range(2*picks):
        game.step(game.legal_actions()[0])
    return game


def neutral(seed,seat):
    return policy(seed,seat,RELEASE|{"architecture":"planning-opening-denial-v1",
                          "opening_denial":{"weights":[0.]*len(FEATURES),"floor":.03}})


class DraftDenialTests(unittest.TestCase):
    def test_fourth_seat_has_no_rival_before_its_second_pick(self):
        g=position(132,3)
        v=g.view()
        picked=v.actions[0].args[0]
        future=project_draft(g.board,v.buildings,3,picked,2,read_snake(RELEASE["snake"]))
        pairs,hands,mask,path=future
        self.assertEqual(tuple(s for s,_ in path),SETUP[3:])
        self.assertEqual(path[0][0],path[1][0])
        self.assertEqual(pairs[3],(path[0][1],path[1][1]))
        self.assertEqual(hands[3],launch_cards(g.board,path[1][1]))

    def test_final_pick_cannot_change_rival_portfolios(self):
        g=position(314,7);v=g.view();b=neutral(2,0)
        self.assertGreater(len(v.actions),1)
        a,c=[project_draft(g.board,v.buildings,0,k.args[0],1,b.lookahead) for k in v.actions[:2]]
        self.assertEqual(a[0][1:],c[0][1:])
        self.assertEqual(a[1][1:],(None,None,None))
        self.assertEqual(c[1][1:],(None,None,None))
        self.assertEqual(options(b,v,v.actions[0]),[])
        older=policy(2,0,RELEASE)
        self.assertEqual(b.choose(v),older.choose(v))

    def test_starting_resources_match_actual_engine_counting_multiplicity(self):
        for seed in range(30,100):
            g=position(seed,4)
            a=next((a for a in g.legal_actions() if max(launch_cards(g.board,a.args[0]))>=2),None)
            if a is not None:break
        self.assertIsNotNone(a)
        expected=launch_cards(g.board,a.args[0])
        self.assertEqual(sum(expected),sum(g.board.resources[t] is not None for t in TOUCHES[a.args[0]]))
        g.step(a)
        self.assertEqual(tuple(g.players[3].cards),expected)

    def test_completed_rival_pair_order_does_not_add_fake_launch(self):
        g=position(99,6);v=g.view();b=neutral(3,v.seat)
        pair=picked_sites(v.buildings)[3]
        p=board_features(g.board)
        self.assertEqual(len(pair),2)
        self.assertEqual(stats(g.board,p,pair,None,0,b.lookahead,False),
                         stats(g.board,p,pair[::-1],None,0,b.lookahead,False))

    def test_options_are_engine_legal_and_keep_own_opening_floor(self):
        count=0
        for seed in range(10,35):
            g=position(seed,1);v=g.view();b=neutral(seed,v.seat)
            base=policy(seed,v.seat,RELEASE).choose(v)
            for action,delta,denial in options(b,v,base):
                g.validate(action)
                self.assertGreaterEqual(delta[0],-.48000001)
                self.assertGreaterEqual(delta[1],-.63000001)
                self.assertGreater(denial,.045)
                count+=1
        self.assertGreater(count,0)

    def test_bad_checkpoint(self):
        with self.assertRaises(ValueError):
            read_denial({"weights":[0.]*len(FEATURES),"floor":True})


if __name__=="__main__":unittest.main()
