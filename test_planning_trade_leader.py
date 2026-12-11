import unittest
from unittest.mock import patch
from planning_trade_defense import DefenseBot
from planning_trade_leader import FEATURES,assessment,policy,read_leader,timing
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine


def candidate(seat, rival, rival_hand=(0,0,2,2,2)):
    c=RELEASE|{"architecture":"planning-trade-leader-v1",
               "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
               "trade_leader":{"weights":[0.]*len(FEATURES),"floor":.4,"mode":"nine"}}
    b=policy(17,seat,c)
    b.beliefs=lambda s:{rival_hand:1.} if s==rival else {}
    return b


class LeaderTest(unittest.TestCase):
    def test_reject_rival_winning_even_when_collecting_a_premium(self):
        g=Game(445); g.phase="main"; nine(g,0)
        g.transfer(None,0,bundle([2,2,3,3,4,4]))
        g.transfer(None,1,bundle([4]))
        g.step(Action("offer",(1,bundle([2,2]),bundle([4]))))
        b=candidate(1,0)
        with patch.object(DefenseBot,"choose",return_value=Action("accept")):
            decline,x=assessment(b,g.view(),Action("accept"))
            self.assertEqual(decline,Action("reject"))
            self.assertEqual(dict(zip(FEATURES,x))["new_rival_build"],1.)
            self.assertEqual(dict(zip(FEATURES,x))["rival_first"],1.)
            self.assertGreater(dict(zip(FEATURES,x))["card_profit"],0)
            g.step(b.choose(g.view()))
        self.assertIsNone(g.offer)
        self.assertFalse(any(a.kind=="city" for a in g.legal_actions()))

    def test_maker_can_cancel_confirm_for_a_rival_one_point_from_win(self):
        g=Game(271); g.phase="main"; nine(g,1)
        g.transfer(None,1,bundle([2,2,3,3,4,4]))
        g.transfer(None,0,bundle([4]))
        g.step(Action("offer",(1,bundle([4]),bundle([2]))))
        g.step(Action("accept"))
        with patch.object(DefenseBot,"choose",return_value=Action("confirm")):
            b=candidate(0,1)
            self.assertEqual(b.choose(g.view()),Action("cancel"))
            g.step(b.choose(g.view()))
        self.assertIsNone(g.offer)

    def test_active_counter_target_has_same_payer_roles_at_confirmation(self):
        g=Game(303); g.phase="main"; nine(g,1)
        g.transfer(None,1,bundle([2,2,3,3,4,4]))
        g.transfer(None,0,bundle([4]))
        g.step(Action("offer",(1,bundle([4]),bundle([2]))))
        g.step(Action("counter",(0,bundle([2,2]),bundle([4]))))
        self.assertEqual(g.actor,0)
        self.assertEqual(g.offer.target,0)
        b=candidate(0,1)
        self.assertEqual(assessment(b,g.view(),Action("accept"))[0],Action("reject"))
        g.step(Action("accept"))
        self.assertEqual(g.actor,0)
        self.assertEqual(assessment(b,g.view(),Action("confirm"))[0],Action("cancel"))
        with patch.object(DefenseBot,"choose",return_value=Action("confirm")):
            g.step(b.choose(g.view()))
        self.assertIsNone(g.offer)
        self.assertEqual(tuple(g.players[0].cards),bundle([4]))

    def test_immediate_own_win_stays_legal_and_beats_rival_risk(self):
        g=Game(439); g.phase="main"; nine(g,0); nine(g,1)
        g.transfer(None,0,bundle([3,3,3,4,4]))
        g.transfer(None,1,bundle([3,4,4,4,4]))
        # Both can collect a new city-capable hand; focal reaches ten first.
        g.step(Action("offer",(1,bundle([3]),bundle([4]))))
        g.step(Action("accept"))
        b=candidate(0,1,(0,0,0,1,4))
        with patch.object(DefenseBot,"choose",return_value=Action("confirm")):
            self.assertIsNone(assessment(b,g.view(),Action("confirm")))
            g.step(b.choose(g.view()))
        city=next(a for a in g.legal_actions() if a.kind=="city")
        g.step(city)
        self.assertEqual(g.winner,0)

    def test_rank_and_turn_order(self):
        self.assertTrue(timing(3,1,0))
        self.assertFalse(timing(3,0,1))
        g=Game(95); g.phase="main"
        g.transfer(None,0,bundle([2]))
        g.transfer(None,1,bundle([4]))
        g.step(Action("offer",(1,bundle([2]),bundle([4]))))
        self.assertIsNone(assessment(candidate(1,0),g.view(),Action("accept")))

    def test_known_quote_must_fit_belief(self):
        g=Game(281); g.phase="main"; nine(g,0)
        g.transfer(None,0,bundle([2,2,3,3,4,4]))
        g.transfer(None,1,bundle([4]))
        g.step(Action("offer",(1,bundle([2,2]),bundle([4]))))
        b=candidate(1,0,(0,0,1,2,2))
        self.assertIsNone(assessment(b,g.view(),Action("accept")))

    def test_validation(self):
        with self.assertRaises(ValueError):
            read_leader({"weights":[0.]*len(FEATURES),"floor":0.4,"mode":"unsupported"})


if __name__=="__main__":unittest.main()
