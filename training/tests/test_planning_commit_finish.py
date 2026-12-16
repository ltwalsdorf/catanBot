import unittest

from planning_commit_finish import after_offer,no_steal_knight,proof,policy,read_commit
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine
from test_planning_certified_finish import road_cut


def trade_position(counter=False):
    g=Game(8635300);g.phase="main";g.turn=4;nine(g,0)
    g.transfer(None,0,bundle([0,0,3,3,4,4]))
    g.transfer(None,1,bundle([2,4]))
    if counter:
        g.step(Action("offer",(1,bundle([0]),bundle([2]))))
        g.step(Action("counter",(0,bundle([4]),bundle([0,0]))))
        g.step(Action("accept"))
    else:
        g.step(Action("offer",(1,bundle([0]),bundle([4]))))
        g.step(Action("accept"))
    return g


def play_checked(t,g,path):
    t.assertTrue(path)
    rng=g.rng.getstate()
    for a in path:
        t.assertIsNone(g.winner)
        g.validate(a);g.step(a);g.check_invariants()
    t.assertEqual(g.winner,0)
    t.assertEqual(rng,g.rng.getstate())


class CommitFinishTests(unittest.TestCase):
    def test_confirm_maker_and_counter_target_use_the_correct_payment(self):
        for counter in (False,True):
            g=trade_position(counter);v=g.view()
            self.assertEqual(g.actor,0)
            self.assertIn(Action("confirm"),v.actions)
            path=proof(v,True,True,True,670,played=True)
            self.assertEqual([a.kind for a in path],["confirm","city"])
            state=after_offer(v,Action("confirm"),True)
            g.step(Action("confirm"))
            self.assertEqual(state.hand,tuple(g.players[0].cards))
            self.assertEqual(state.hand_sizes,tuple(sum(p.cards) for p in g.players))
            play_checked(self,g,path[1:])

    def test_unaccepted_offer_is_never_promised(self):
        g=Game(8635301);g.phase="main";g.turn=4;nine(g,0)
        g.transfer(None,0,bundle([0,3,3,4,4]));g.transfer(None,1,bundle([4]))
        g.step(Action("offer",(1,bundle([0]),bundle([4]))))
        self.assertEqual(g.actor,1)
        self.assertEqual(proof(g.view(),True,True,True,670),())
        self.assertIsNone(after_offer(g.view(),Action("confirm"),False))

    def test_a_pending_trade_can_be_cancelled_to_take_a_real_win(self):
        g=trade_position()
        g.transfer(None,0,bundle([4]))
        p=proof(g.view(),True,False,False,420)
        self.assertTrue(p)
        play_checked(self,g,p)

    def test_knight_uses_legal_no_steal_robber_then_city(self):
        g=road_cut();g.turn=4;g.roads=[None]*len(g.roads);g.road_award=None
        g.players[0].knights=2
        g.players[0].development.append(("knight",0));g.deck.remove("knight")
        p=no_steal_knight(g.view(),3,420)
        self.assertEqual([a.kind for a in p],["knight","robber","city"])
        self.assertIsNone(p[1].args[1])
        play_checked(self,g,p)

    def test_offer_shadow_respects_development_eligibility_and_hidden_hand(self):
        g=trade_position();g.players[0].development.extend((("plenty",1),("monopoly",4)))
        g.deck.remove("plenty");g.deck.remove("monopoly")
        v=g.view()
        enabled=after_offer(v,Action("confirm"),False)
        disabled=after_offer(v,Action("confirm"),True)
        self.assertTrue(any(a.kind=="plenty" for a in enabled.actions))
        self.assertFalse(any(a.kind in ("plenty","monopoly") for a in disabled.actions))
        self.assertFalse(any(a.kind=="monopoly" for a in enabled.actions))

    def test_policy_queues_only_valid_deterministic_suffix(self):
        g=trade_position(True)
        b=policy(15,0,RELEASE|{"architecture":"planning-commit-finish-v1",
                               "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670}})
        self.assertEqual(b.choose(g.view()),Action("confirm"))
        g.step(Action("confirm"))
        a=b.choose(g.view())
        self.assertEqual(a.kind,"city")
        g.step(a);self.assertEqual(g.winner,0)

    def test_bad_budget(self):
        with self.assertRaises(ValueError):read_commit({"trade":True,"knight":True,"deep":True,"budget":True})


if __name__=="__main__":unittest.main()
