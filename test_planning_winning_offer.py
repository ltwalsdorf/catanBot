import unittest
from planning_winning_offer import policy,search
from simulator import Action
from test_planning_commit_finish import trade_position,play_checked
from test_planning_trade_defense import RELEASE

def model():
    return policy(77,0,RELEASE|{"architecture":"planning-winning-offer-v1",
        "commit_finish":{"trade":True,"knight":True,"deep":True,"budget":670},
        "winning_offer":{"max_pay":3,"min_close":.12}})

class WinningOfferTests(unittest.TestCase):
    def test_quote_has_exact_suffix_only_after_actual_confirmation(self):
        g=trade_position()
        g.step(Action("cancel"))
        b=model()
        b.beliefs=lambda p:{tuple(g.players[p].cards):1.}
        v=g.view()
        a,path,_=search(b,v,3,.12,True)
        self.assertEqual(a.kind,"offer")
        self.assertEqual([s.kind for s in path],["city"])
        g.validate(a)
        self.assertFalse(b.cert_queue)
        g.step(a)
        self.assertFalse(g.accepted)
        self.assertFalse(b.cert_queue)
        g.step(Action("accept"))
        self.assertEqual(b.choose(g.view()),Action("confirm"))
        g.step(Action("confirm"))
        play_checked(self,g,path)

    def test_failed_quote_consumes_turn_allowance_but_not_cards(self):
        g=trade_position();g.step(Action("cancel"));b=model()
        b.beliefs=lambda p:{tuple(g.players[p].cards):1.}
        # Isolate the overlay from the baseline's unrelated possible actions.
        from unittest.mock import patch
        from planning_commit_finish import CommitFinishBot
        with patch.object(CommitFinishBot,"choose",return_value=Action("end")):
            a=b.choose(g.view())
            self.assertEqual(a.kind,"offer")
            self.assertEqual(b.last_offer,g.turn)
            h=g.view().hand
            g.step(a);g.step(Action("reject"))
            self.assertEqual(g.view().hand,h)
            self.assertEqual(b.choose(g.view()),Action("end"))
            self.assertFalse(b.cert_queue)

    def test_no_unfunded_or_preroll_offer(self):
        g=trade_position();g.step(Action("cancel"));b=model()
        b.beliefs=lambda p:{(0,0,0,0,0):1.}
        self.assertEqual(search(b,g.view(),3,.12,True),())
        g.phase="roll"
        self.assertEqual(search(b,g.view(),3,.12,True),())

if __name__=="__main__":
    unittest.main()
